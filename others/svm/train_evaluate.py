"""Wikidata-only Linear SVM experiments; PCSS is opened after model selection.

Scores describe name spelling patterns, not a person's nationality/ethnicity.
Run from the project root: python others/svm/train_evaluate.py
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')

import argparse
import csv
import hashlib
import json
import platform
import re
import time
import unicodedata
import warnings
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, precision_recall_curve,
                             roc_auc_score)
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs' / 'svm'
SEED = 42


def normalize(name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError('Name must be a non-empty string')
    return ' '.join(unicodedata.normalize('NFKC', name).casefold().split())


def group_key(name):
    text = ''.join(c for c in unicodedata.normalize('NFKD', normalize(name))
                   if not unicodedata.combining(c))
    # Ignore name order, accents, initials punctuation and joined syllable hyphens.
    # Preserve non-Latin letters to avoid grouping unrelated Unicode names together.
    return ' '.join(sorted(re.findall(r'[^\W\d_]+', text.replace('-', '').replace("'", ''))))


def score_value(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if np.isfinite(value) and 0 <= value <= 1 else None


def read_jsonl(path):
    with path.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    for row in rows:
        normalize(row['name'])
        if type(row['label']) is not int or row['label'] not in (0, 1):
            raise ValueError(f'Invalid binary label in {path}')
    return rows


def clean_splits(original_train, original_dev, test):
    test_keys = {group_key(r['name']) for r in test}
    test_qids = {r['wikidata_qid'] for r in test}
    dev = [r for r in original_dev if group_key(r['name']) not in test_keys
           and r['wikidata_qid'] not in test_qids]
    train_without_test = [r for r in original_train if group_key(r['name']) not in test_keys
                          and r['wikidata_qid'] not in test_qids]
    dev_keys = {group_key(r['name']) for r in dev}
    dev_qids = {r['wikidata_qid'] for r in dev}
    train = [r for r in train_without_test if group_key(r['name']) not in dev_keys
             and r['wikidata_qid'] not in dev_qids]
    return train, dev, {
        'train_removed_against_test': len(original_train)-len(train_without_test),
        'train_removed_against_dev': len(train_without_test)-len(train),
        'dev_removed_against_test': len(original_dev)-len(dev)}


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def select_thresholds(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-15)
    best = int(np.argmax(f1))
    eligible = np.flatnonzero(precision[:-1] >= 0.95)
    p95 = int(eligible[np.argmax(recall[eligible])]) if len(eligible) else None
    return {'f1': float(thresholds[best]),
            'precision95': float(thresholds[p95]) if p95 is not None else None}


def binary_metrics(y, scores, threshold, probability=True):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores)
    pred = scores >= threshold
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    m = {'n': len(y), 'positive': int(y.sum()), 'threshold': float(threshold),
         'precision': p, 'recall': r, 'f1': 2*p*r/(p+r) if p+r else 0.0,
         'accuracy': (tp+tn)/len(y), 'specificity': tn/(tn+fp) if tn+fp else 0.0,
         'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}
    if len(np.unique(y)) == 2:
        m['roc_auc'] = float(roc_auc_score(y, scores))
        m['average_precision'] = float(average_precision_score(y, scores))
    if probability:
        m.update(mae=float(np.mean(abs(scores-y))),
                 rmse=float(np.sqrt(np.mean((scores-y)**2))),
                 brier=float(brier_score_loss(y, scores)))
        bins = np.minimum((scores*10).astype(int), 9)
        m['ece_10_bins'] = float(sum(
            np.mean(bins == b) * abs(np.mean(scores[bins == b])-np.mean(y[bins == b]))
            for b in range(10) if np.any(bins == b)))
    z = 1.959963984540054
    n = tp + fn
    if n:
        mid = (r+z*z/(2*n))/(1+z*z/n)
        half = z*np.sqrt(r*(1-r)/n+z*z/(4*n*n))/(1+z*z/n)
        m['recall_wilson95'] = [float(mid-half), float(mid+half)]
    return m


def features(family):
    common = dict(lowercase=False, strip_accents='unicode', min_df=3,
                  sublinear_tf=True, dtype=np.float32)
    char = TfidfVectorizer(analyzer='char', ngram_range=(2, 5),
                          max_features=150000, **common)
    if family == 'char_2_5':
        return char
    if family == 'char_wb_1_4':
        return TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 4),
                               max_features=100000, **common)
    if family == 'char_plus_word':
        word = TfidfVectorizer(analyzer='word', ngram_range=(1, 1),
                              token_pattern=r'(?u)\b[^\W\d_]{2,}\b',
                              max_features=30000, **common)
        return FeatureUnion([('char', char), ('word', word)], n_jobs=1)
    raise ValueError(f'Unknown feature family: {family}')


def profile(rows):
    return {'n': len(rows), 'positive': sum(r['label'] for r in rows),
            'category': dict(Counter(r['category'] for r in rows)),
            'unique_keys': len({group_key(r['name']) for r in rows})}


def predict_batches(vectorizer, calibrated, names):
    values = []
    started = time.perf_counter()
    for start in range(0, len(names), 20000):
        x = vectorizer.transform([normalize(n) for n in names[start:start+20000]])
        values.append(calibrated.predict_proba(x)[:, 1])
    return np.concatenate(values), time.perf_counter()-started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate-only', action='store_true',
                        help='Reuse frozen models and thresholds; never tune on final tests')
    parser.add_argument('--test', type=Path, default=ROOT/'data/wikidata/test.jsonl',
                        help='Final test JSONL, never substituted with validation data')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    train_path = ROOT/'data/wikidata/train.jsonl'
    dev_path = ROOT/'data/wikidata/val.jsonl'
    test_path = args.test.resolve()
    if not test_path.is_file():
        raise FileNotFoundError(f'Final test dataset is required: {test_path}')
    original = read_jsonl(train_path)
    original_dev = read_jsonl(dev_path)
    test = read_jsonl(test_path)
    test_keys = {group_key(r['name']) for r in test}
    train, dev, removed = clean_splits(original, original_dev, test)
    for a, b in [(train, dev), (train, test), (dev, test)]:
        assert not {group_key(r['name']) for r in a} & {group_key(r['name']) for r in b}
        assert not {r['wikidata_qid'] for r in a} & {r['wikidata_qid'] for r in b}
    audit = {'raw_train': len(original), 'raw_dev': len(original_dev), **removed,
             'train': profile(train), 'dev': profile(dev), 'wikidata_test': profile(test),
             'train_sha256': sha256(train_path), 'dev_sha256': sha256(dev_path),
             'test_sha256': sha256(test_path),
             'test_file': str(test_path),
             'seed': SEED, 'split': 'Explicit train.jsonl / val.jsonl / test.jsonl',
             'pairwise_group_overlap': 0, 'pairwise_qid_overlap': 0,
             'test_duplicates_by_group': len(test)-len(test_keys)}
    if args.evaluate_only:
        previous_audit = json.loads((OUT/'data_audit.json').read_text(encoding='utf-8'))
        if audit != previous_audit:
            raise ValueError('Dataset or split changed; frozen models cannot be reused')
    save_json(OUT/'data_audit.json', audit)
    split_rows = [{'qid': r['wikidata_qid'], 'name': r['name'], 'label': r['label'],
                   'group_key': group_key(r['name']), 'split': split}
                  for split, rows in [('train', train), ('dev', dev), ('test', test)]
                  for r in rows]
    write_csv(OUT/'split_manifest.csv', split_rows)
    print('DATA AUDIT', json.dumps(audit), flush=True)
    train_names = [normalize(r['name']) for r in train]
    dev_names = [normalize(r['name']) for r in dev]
    y_train = np.array([r['label'] for r in train])
    y_dev = np.array([r['label'] for r in dev])
    experiments, finalists = [], {}
    if args.evaluate_only:
        frozen = json.loads((OUT/'selection_frozen.json').read_text(encoding='utf-8'))
        finalists = {f: joblib.load(OUT/f'{f}.joblib') for f in frozen['finalists']}
        for family, bundle in finalists.items():
            assert bundle['config'] == frozen['finalists'][family]['config']
            assert bundle['thresholds'] == frozen['finalists'][family]['thresholds']
    for family in ([] if args.evaluate_only else ['char_2_5', 'char_wb_1_4', 'char_plus_word']):
        vectorizer = features(family)
        t = time.perf_counter()
        x_train = vectorizer.fit_transform(train_names)
        x_dev = vectorizer.transform(dev_names)
        vectorize_seconds = time.perf_counter()-t
        print('FEATURES', family, x_train.shape, 'seconds', vectorize_seconds, flush=True)
        winner = None
        for c in [0.3, 1.0, 3.0]:
            for weight in [None, 'balanced']:
                classifier = LinearSVC(C=c, class_weight=weight, dual='auto',
                                       max_iter=10000, tol=1e-4, random_state=SEED)
                t = time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always', ConvergenceWarning)
                    classifier.fit(x_train, y_train)
                if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                    raise RuntimeError('SVM did not converge; do not report this candidate')
                fit_seconds = time.perf_counter()-t
                margins = classifier.decision_function(x_dev)
                m = binary_metrics(y_dev, margins, 0.0, probability=False)
                row = {'family': family, 'C': c, 'class_weight': weight or 'none',
                       'n_features': x_train.shape[1], 'vectorize_seconds': vectorize_seconds,
                       'fit_seconds': fit_seconds, 'iterations': int(classifier.n_iter_),
                       **m}
                experiments.append(row)
                print('CANDIDATE', json.dumps(row), flush=True)
                if winner is None or m['f1'] > winner[0]['f1']:
                    winner = (row, classifier)
        config, classifier = winner
        calibrated = CalibratedClassifierCV(FrozenEstimator(classifier), method='sigmoid')
        calibrated.fit(x_dev, y_dev)
        dev_scores = calibrated.predict_proba(x_dev)[:, 1]
        thresholds = {'default': 0.5, **select_thresholds(y_dev, dev_scores)}
        finalists[family] = {'vectorizer': vectorizer, 'classifier': classifier,
                            'calibrated': calibrated, 'thresholds': thresholds,
                            'config': config}
        joblib.dump(finalists[family], OUT/f'{family}.joblib', compress=3)
        del x_train, x_dev
    if not args.evaluate_only:
        write_csv(OUT/'experiments.csv', experiments)
        selected = max(finalists, key=lambda f: finalists[f]['config']['f1'])
        frozen = {'selected_family': selected, 'selection_metric': 'dev F1 at raw SVM margin >= 0',
              'primary_threshold': 'dev calibrated F1 maximum',
              'calibration': 'sigmoid on dev only; same dev used for tuning/calibration/threshold',
              'finalists': {f: {'config': b['config'], 'thresholds': b['thresholds']}
                            for f, b in finalists.items()}}
        # This file is written before any final evaluation predictions or PCSS reads.
        save_json(OUT/'selection_frozen.json', frozen)
    selected = frozen['selected_family']
    print('SELECTION FROZEN', selected, flush=True)
    y_test = np.array([r['label'] for r in test])
    results = {'audit': audit, 'selection': frozen, 'wikidata': {}, 'pcss': {},
               'execution_mode': 'evaluate_only' if args.evaluate_only else 'train_and_evaluate',
               'environment': {'python': platform.python_version(), 'sklearn': sklearn.__version__,
                               'numpy': np.__version__, 'scipy': scipy.__version__}}
    wiki_scores = {}
    for family, bundle in finalists.items():
        scores, seconds = predict_batches(bundle['vectorizer'], bundle['calibrated'],
                                          [r['name'] for r in test])
        wiki_scores[family] = scores
        results['wikidata'][family] = {k: binary_metrics(y_test, scores, v)
                                      for k, v in bundle['thresholds'].items() if v is not None}
        results['wikidata'][family]['predict_seconds'] = seconds
    bundle = finalists[selected]
    primary_threshold = bundle['thresholds']['f1']
    scores = wiki_scores[selected]
    wiki_rows = [{'qid': r['wikidata_qid'], 'name': r['name'], 'label': r['label'],
                 'score': float(s), 'prediction': int(s >= primary_threshold),
                 'category': r['category'], 'ambiguous_surname': r['ambiguous_surname']}
                for r, s in zip(test, scores)]
    write_csv(OUT/'wikidata_predictions.csv', wiki_rows)
    errors = [r for r in wiki_rows if r['label'] != r['prediction']]
    errors.sort(key=lambda r: abs(r['score']-r['label']), reverse=True)
    write_csv(OUT/'wikidata_errors.csv', errors)
    results['wikidata_groups'] = []
    for field in ['category', 'ambiguous_surname', 'order']:
        for value in sorted({str(r[field]) for r in test}):
            mask = np.array([str(r[field]) == value for r in test])
            results['wikidata_groups'].append({'field': field, 'value': value,
                **binary_metrics(y_test[mask], scores[mask], primary_threshold)})
    results['wikidata_threshold_diagnostic'] = [binary_metrics(y_test, scores, v)
                                               for v in np.arange(0.1, 1.0, 0.1)]
    save_json(OUT/'metrics.json', results)
    # Final external test only: no PCSS row is fitted, calibrated, or used for selection.
    pcss_path = ROOT/'data/pcss/pcss.llm_names.json'
    lm_path = ROOT/'others/김모세/pcss.charlm_names.json'
    # Keep only fields needed for evaluation to avoid paging on this 8 GiB machine.
    pcss = [{k: r[k] for k in ('_id', 'name', 'score') if k in r}
            for r in json.loads(pcss_path.read_text(encoding='utf-8'))]
    lm = [{k: r[k] for k in ('_id', 'name', 'score') if k in r}
          for r in json.loads(lm_path.read_text(encoding='utf-8'))]
    if len(pcss) != len(lm) or not all(a['_id'] == b['_id'] and a['name'] == b['name']
                                     for a, b in zip(pcss, lm)):
        raise ValueError('PCSS/n-gram row ID and name alignment failed')
    eligible = [i for i, r in enumerate(pcss) if score_value(r.get('score')) is not None]
    pcss_names = [pcss[i]['name'] for i in eligible]
    reference = np.array([score_value(pcss[i]['score']) for i in eligible])
    lm_scores = np.array([score_value(lm[i]['score']) for i in eligible])
    if any(v is None for v in lm_scores):
        raise ValueError('Invalid n-gram score on the common comparison set')
    y_pcss = (reference >= 0.5).astype(int)
    seen_keys = {group_key(r['name']) for r in train+dev}
    no_overlap = np.array([group_key(n) not in seen_keys for n in pcss_names])
    # Stricter diagnostic excludes names present in either Wikidata development or test.
    all_wiki_keys = seen_keys | test_keys
    no_wiki_overlap = np.array([group_key(n) not in all_wiki_keys for n in pcss_names])
    scopes = {'all_scored': np.ones(len(eligible), dtype=bool),
              'no_train_dev_overlap': no_overlap, 'no_any_wikidata_overlap': no_wiki_overlap}
    results['pcss_audit'] = {'raw_rows': len(pcss), 'valid_scores': len(eligible),
                            'excluded_missing_or_invalid_score': len(pcss)-len(eligible),
                            'positive': int(y_pcss.sum()),
                            'train_dev_overlap_rows': int((~no_overlap).sum()),
                            'any_wikidata_overlap_rows': int((~no_wiki_overlap).sum()),
                            'llm_sha256': sha256(pcss_path), 'charlm_sha256': sha256(lm_path),
                            'row_id_name_alignment': True,
                            'reference': 'LLM score >= 0.5, not independently verified gold',
                            'qwen_pcss_predictions_available': False}
    pcss_scores = {}
    for family, b in finalists.items():
        ps, seconds = predict_batches(b['vectorizer'], b['calibrated'], pcss_names)
        pcss_scores[family] = ps
        results['pcss'][family] = {scope: {k: binary_metrics(y_pcss[mask], ps[mask], t)
                                  for k, t in b['thresholds'].items() if t is not None}
                                  for scope, mask in scopes.items()}
        results['pcss'][family]['predict_seconds'] = seconds
        print('PCSS', family, json.dumps(results['pcss'][family]['all_scored']['f1']), flush=True)
    results['pcss']['charlm'] = {scope: binary_metrics(y_pcss[mask], lm_scores[mask], 0.5)
                                for scope, mask in scopes.items()}
    ps = pcss_scores[selected]
    svm_pred = ps >= primary_threshold
    lm_pred = lm_scores >= 0.5
    results['pcss_pairwise'] = {scope: {
        'n': int(mask.sum()), 'svm_lm_agreement': float(np.mean(svm_pred[mask] == lm_pred[mask])),
        'svm_correct_lm_wrong': int(np.sum(mask & (svm_pred == y_pcss) & (lm_pred != y_pcss))),
        'lm_correct_svm_wrong': int(np.sum(mask & (lm_pred == y_pcss) & (svm_pred != y_pcss))),
        'both_wrong': int(np.sum(mask & (svm_pred != y_pcss) & (lm_pred != y_pcss)))}
        for scope, mask in scopes.items()}
    results['pcss_score_bands'] = []
    for name, mask in [('0 <= q < 0.5', reference < 0.5),
                       ('0.5 <= q < 0.9', (reference >= 0.5) & (reference < 0.9)),
                       ('0.9 <= q < 1', (reference >= 0.9) & (reference < 1)),
                       ('q = 1', reference == 1)]:
        results['pcss_score_bands'].append({'band': name,
            'svm': binary_metrics(y_pcss[mask], ps[mask], primary_threshold),
            'charlm': binary_metrics(y_pcss[mask], lm_scores[mask], 0.5)})
    prediction_rows = [{'id': pcss[i]['_id']['$oid'], 'name': pcss[i]['name'],
                        'llm_score': float(reference[j]), 'llm_label': int(y_pcss[j]),
                        'svm_score': float(ps[j]), 'svm_label': int(svm_pred[j]),
                        'charlm_score': float(lm_scores[j]), 'charlm_label': int(lm_pred[j]),
                        'train_dev_overlap': bool(not no_overlap[j])}
                       for j, i in enumerate(eligible)]
    write_csv(OUT/'pcss_predictions.csv', prediction_rows)
    disagreement_rows = [r for r in prediction_rows if
                         r['svm_label'] != r['llm_label'] or r['charlm_label'] != r['llm_label']]
    write_csv(OUT/'pcss_disagreements.csv', disagreement_rows)
    historical = json.loads((ROOT/'others/김모세/pcss_disagreements.json').read_text(encoding='utf-8'))
    # Join only unambiguous normalized names. Duplicate names are reported, never overwritten.
    lookup = {}
    for j, name in enumerate(pcss_names):
        lookup.setdefault(normalize(name), []).append(j)
    joined, unmatched, ambiguous = [], 0, 0
    for record in historical['records']:
        indices = lookup.get(normalize(record['name']), [])
        if not indices:
            unmatched += 1
            continue
        if len(indices) != 1:
            ambiguous += 1
            continue
        j = indices[0]
        joined.append({**record, 'svm_score': float(ps[j]), 'svm_label': int(svm_pred[j]),
                       'current_llm_label': int(y_pcss[j]),
                       'current_charlm_label': int(lm_pred[j]),
                       'svm_matches_record_reference': int(svm_pred[j]) == record['grok_label'],
                       'current_lm_matches_record_model': int(lm_pred[j]) == record['model_label']})
    save_json(OUT/'historical_disagreements_svm.json', {'meta': historical['meta'], 'records': joined})
    results['historical_disagreements'] = {'source_meta': historical['meta'],
        'joined': len(joined), 'unmatched': unmatched, 'ambiguous_name': ambiguous,
        'current_llm_label_mismatches': sum(r['current_llm_label'] != r['grok_label'] for r in joined),
        'current_lm_label_mismatches': sum(not r['current_lm_matches_record_model'] for r in joined),
        'groups': []}
    for cause in sorted({r['likely_cause'] for r in joined}):
        rr = [r for r in joined if r['likely_cause'] == cause]
        results['historical_disagreements']['groups'].append({'cause': cause, 'n': len(rr),
            'svm_matches_reference': sum(r['svm_matches_record_reference'] for r in rr),
            'svm_matches_reference_rate': sum(r['svm_matches_record_reference'] for r in rr)/len(rr)})
    names = bundle['vectorizer'].get_feature_names_out()
    coef = bundle['classifier'].coef_[0]
    order = np.argsort(coef)
    results['feature_weights'] = {'positive': [{'feature': str(names[i]), 'weight': float(coef[i])}
                                              for i in order[-15:][::-1]],
                                  'negative': [{'feature': str(names[i]), 'weight': float(coef[i])}
                                              for i in order[:15]]}
    results['model_sizes_bytes'] = {f: (OUT/f'{f}.joblib').stat().st_size for f in finalists}
    results['total_seconds'] = time.perf_counter()-started
    save_json(OUT/'metrics.json', results)
    print('COMPLETE', json.dumps({'selected': selected,
          'wikidata': results['wikidata'][selected]['f1'],
          'pcss': results['pcss'][selected]['all_scored']['f1'],
          'total_seconds': results['total_seconds']}), flush=True)


if __name__ == '__main__':
    main()
