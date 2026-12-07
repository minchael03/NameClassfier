"""One fixed component-margin ablation; reuse the frozen role/style baseline."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import scipy
from scipy.sparse import csr_matrix, hstack
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from others.svm_style_profiles import experiment as old
from others.svm_component_scores.features import (NAMES, ComponentScorer, ComponentVectorizer,
    body_tokens, donor, training_tokens, self_check)

OUT = ROOT / 'outputs/svm_component_scores_20261206'
SOURCE, DATA, COMMON = old.OUT, old.DATA, old.COMMON
read, save, sha = old.read, old.save, old.sha


def token_vectorizer():
    return TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 4), min_df=2,
                          max_features=100000, sublinear_tf=True, dtype=np.float64)


def linear_svm(verbose=0):
    return LinearSVC(C=1, class_weight='balanced', dual=False, tol=1e-4,
                     max_iter=10000, random_state=42, verbose=verbose)


def contribution_audit(bundle, records):
    v, model = bundle['vectorizer'], bundle['classifier']
    original = v.base if isinstance(v, ComponentVectorizer) else v
    k = len(original.base_vectorizer.base_vectorizer.vocabulary_)
    sizes = [k, 32768, k, k, 4] + [1]*6
    names = ['global_char', 'position', 'first_body', 'last_body', 'surname_flags', *old.NAMES]
    if isinstance(v, ComponentVectorizer):
        sizes += [1, 1]
        names += NAMES
    x = v.transform([r['text'] for r in records])
    assert sum(sizes) == x.shape[1] and list(model.classes_) == [0, 1, 2]
    coefficients = model.coef_[1] - model.coef_[2]
    values, start = {}, 0
    for name, size in zip(names, sizes):
        values[name] = np.asarray(x[:, start:start+size].dot(coefficients[start:start+size])).ravel()
        start += size
    values['intercept'] = np.full(len(records), model.intercept_[1] - model.intercept_[2])
    scores = model.decision_function(x)
    assert np.allclose(sum(values.values()), scores[:, 1]-scores[:, 2], rtol=1e-10, atol=1e-10)
    predictions = model.classes_[scores.argmax(axis=1)]
    if not isinstance(v, ComponentVectorizer):
        assert np.array_equal(predictions, [r['predicted_class'] for r in records])
    result = []
    for i, r in enumerate(records):
        entry = {'text': r['text'], 'test_line': r['test_line'], 'truth': r['pattern_class'],
                 'prediction': int(predictions[i]), 'aug_given': r.get('aug_given'),
                 'gap_1_minus_2': float(scores[i, 1]-scores[i, 2]),
                 'contributions': {name: float(a[i]) for name, a in values.items()}}
        if isinstance(v, ComponentVectorizer):
            tokens = body_tokens(r['text'], original.surnames)
            entry['component_tokens'] = list(tokens)
            entry['component_W_margins'] = v.auxiliary.margins(list(tokens)).tolist()
        result.append(entry)
    return result


def prepare():
    self_check()
    manifest = read(DATA / 'manifest.json')
    folds = old.FoldMap(read(SOURCE / 'fold_components.json'))
    n = manifest['splits']['train']['rows']
    assigned = np.memmap(SOURCE / 'oof_folds.bin', dtype=np.int8, mode='r', shape=(n,))
    labels = np.memmap(SOURCE / 'labels.bin', dtype=np.int8, mode='r', shape=(n,))
    base_v = joblib.load(SOURCE / 'both/vectorizer.joblib')
    bank = base_v.surnames
    corpus = [[set(), set()] for _ in range(3)]
    counts = Counter()
    digest = hashlib.sha256()
    with (DATA / 'train.jsonl').open('rb') as stream:
        for i, line in enumerate(stream):
            digest.update(line)
            r = json.loads(line)
            fold = folds.fold(r['group_id'])
            assert fold == assigned[i] and r['pattern_class'] == labels[i]
            item = donor(r, bank)
            if item:
                label, tokens = item
                corpus[fold][label].update(tokens)
                counts[f'donor_rows_{label}'] += 1
            if (i+1) % 1000000 == 0:
                print('COMPONENT AUDIT', i+1, flush=True)
    assert i+1 == n and digest.hexdigest() == manifest['splits']['train']['sha256']
    assert not any(corpus[a][1] & corpus[b][1] for a, b in [(0, 1), (0, 2), (1, 2)])
    save(OUT / 'component_corpus.json', [[sorted(s) for s in pair] for pair in corpus])
    save(OUT / 'component_audit.json', {**dict(counts), 'train_rows': n,
        'unique_types_by_fold_K_W': [[len(s) for s in pair] for pair in corpus],
        'K_crossfold_shared_types': len((corpus[0][0]&corpus[1][0]) | (corpus[0][0]&corpus[2][0]) | (corpus[1][0]&corpus[2][0])),
        'W_crossfold_shared_types': 0, 'all_row_source_fold_and_label_parity': True,
        'train_sha256': digest.hexdigest()})
    fit_notes = {}
    scorers = []
    for excluded in [0, 1, 2, None]:
        name = 'full' if excluded is None else str(excluded)
        pair, ambiguous = training_tokens(corpus, excluded)
        tokens = pair[0] + pair[1]
        y = np.r_[np.zeros(len(pair[0]), dtype=np.int8), np.ones(len(pair[1]), dtype=np.int8)]
        assert all(len(s) > 0 for s in pair)
        v = token_vectorizer()
        x = v.fit_transform(tokens)
        m = linear_svm()
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            m.fit(x, y)
        assert not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        scorer = ComponentScorer(v, m)
        joblib.dump(scorer, OUT / f'aux_{name}.joblib', compress=3)
        save(OUT / f'aux_{name}_tokens.json', {'K': pair[0], 'W': pair[1], 'ambiguous_removed': ambiguous})
        note = {'types_K_W': list(map(len, pair)), 'ambiguous_removed': len(ambiguous),
                'features': x.shape[1], 'iterations': int(m.n_iter_), 'convergence_warning': False,
                'fit_seconds': time.perf_counter()-start, 'sha256': sha(OUT / f'aux_{name}.joblib')}
        if excluded is not None:
            held, ambiguity = training_tokens([corpus[excluded]])
            truth = np.r_[np.zeros(len(held[0]), dtype=int), np.ones(len(held[1]), dtype=int)]
            prediction = (scorer.margins(held[0]+held[1]) > 0).astype(int)
            note['held_types_K_W'] = list(map(len, held))
            note['held_ambiguity_removed'] = len(ambiguity)
            note['held_macro_f1'] = float(f1_score(truth, prediction, average='macro', zero_division=0))
            note['held_confusion_K_W'] = confusion_matrix(truth, prediction, labels=[0, 1]).tolist()
            note['held_seen_in_training_K_W'] = [len(set(s) & set(tokens)) for s in held]
            scorers.append(scorer)
        else:
            full = scorer
        fit_notes[name] = note
        print('AUX FIT COMPLETE', name, note, flush=True)
    save(OUT / 'auxiliary_fits.json', fit_notes)
    raw = np.memmap(OUT / 'oof_component.bin', dtype=np.float64, mode='w+', shape=(n, 2))
    total, squares, offset = np.zeros(2), np.zeros(2), 0
    for rows in old.base.batches(DATA / 'train.jsonl', size=10000):
        fs = assigned[offset:offset+len(rows)]
        values = np.zeros((len(rows), 2))
        for fold in range(3):
            ids = np.flatnonzero(fs == fold)
            if len(ids):
                values[ids] = scorers[fold].features([rows[j]['text'] for j in ids], bank)
        raw[offset:offset+len(rows)] = values
        total += values.sum(axis=0)
        squares += (values*values).sum(axis=0)
        offset += len(rows)
        if offset % 500000 == 0:
            print('COMPONENT OOF FEATURES', offset, flush=True)
    assert offset == n
    raw.flush()
    scale = np.maximum(np.sqrt(np.maximum(squares/n-(total/n)**2, 0)), .05)
    save(OUT / 'scaling.json', {'std': scale.tolist(), 'mean': (total/n).tolist(),
        'with_mean': False, 'std_floor': .05, 'clip': [-5, 5], 'gain': .25, 'fit_on': 'OOF train only'})
    wrapper = ComponentVectorizer(base_v, full, scale)
    folder = OUT / 'component'
    folder.mkdir(exist_ok=True)
    joblib.dump(wrapper, folder / 'vectorizer.joblib', compress=3)
    cache = folder / 'cache'
    cache.mkdir(exist_ok=True)
    x, y, meta = old.load_cache('both')
    old_profiles = joblib.load(SOURCE / 'oof_profiles.joblib')
    nnz, checks = 0, []
    with (cache/'data.bin').open('wb') as df, (cache/'indices.bin').open('wb') as ix, (cache/'indptr.bin').open('wb') as ptr:
        np.array([0], dtype=np.int32).tofile(ptr)
        offset = 0
        for rows in old.base.batches(DATA / 'train.jsonl', size=10000):
            stop = offset+len(rows)
            new = hstack([x[offset:stop], csr_matrix(old.scale_features(raw[offset:stop], scale))], format='csr')
            if offset in [0, 10000, 2500000, 3800000]:
                for j in range(3):
                    fold = assigned[offset+j]
                    direct = wrapper.transform([rows[j]['text']], auxiliary=scorers[fold], profile=old_profiles[fold])
                    diff = new[j]-direct
                    assert not diff.nnz or np.max(np.abs(diff.data)) < 1e-12
                checks.append({'start_row': offset, 'OOF_CSR_parity': 'pass'})
            new.data.astype(np.float64, copy=False).tofile(df)
            new.indices.astype(np.int32, copy=False).tofile(ix)
            (new.indptr[1:].astype(np.int64)+nnz).astype(np.int32).tofile(ptr)
            nnz += new.nnz
            assert nnz < np.iinfo(np.int32).max
            offset = stop
    save(cache / 'matrix.json', {**meta, 'features': meta['features']+2, 'nnz': nnz,
         'added_features': NAMES, 'prefix_features': meta['features']})
    save(OUT / 'prepare_complete.json', {'train_sha256': digest.hexdigest(), 'cache_checks': checks})
    print('PREPARE COMPLETE', n, nnz, flush=True)


def load_cache():
    cache = OUT / 'component/cache'
    m = read(cache / 'matrix.json')
    x = csr_matrix((np.memmap(cache/'data.bin', dtype=np.float64, mode='r', shape=(m['nnz'],)),
        np.memmap(cache/'indices.bin', dtype=np.int32, mode='r', shape=(m['nnz'],)),
        np.memmap(cache/'indptr.bin', dtype=np.int32, mode='r', shape=(m['rows']+1,))),
        shape=(m['rows'], m['features']), copy=False)
    y = np.memmap(SOURCE/'labels.bin', dtype=np.int8, mode='r', shape=(m['rows'],))
    return x, y, m


def fit():
    x, y, meta = load_cache()
    v = joblib.load(OUT / 'component/vectorizer.joblib')
    model = linear_svm(verbose=1)
    print('FIT START component', x.shape, x.nnz, flush=True)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(x, y)
    assert not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    seconds = time.perf_counter()-start
    del x, y
    gc.collect()
    truth, predictions = [], []
    for rows in old.base.batches(DATA/'validation.jsonl', size=10000):
        truth.extend(r['pattern_class'] for r in rows)
        predictions.extend(model.predict(v.transform([r['text'] for r in rows])).tolist())
    result = {'fit_seconds': seconds, 'iterations': int(model.n_iter_), 'convergence_warning': False,
              **meta, **old.base.metric(np.array(truth), np.array(predictions))}
    save(OUT/'component/validation.json', result)
    joblib.dump({'vectorizer': v, 'classifier': model, 'config': result, 'classes': [0, 1, 2]},
                OUT/'component/model.joblib', compress=3)
    save(OUT/'component/fit_complete.json', {'sha256': sha(OUT/'component/model.joblib')})
    print('FIT COMPLETE component', result['macro_f1'], seconds, flush=True)


def evaluate():
    old.previous.OUT = OUT
    bundle = joblib.load(OUT/'component/model.joblib')
    old.previous.common_evaluate(bundle, OUT/'component')
    save(OUT/'component/contributions.json', contribution_audit(bundle, read(OUT/'reference_2_to_1.json')))


def run_child(phase):
    log = OUT/'logs'/f'{phase}.log'
    log.parent.mkdir(exist_ok=True)
    command = [sys.executable, '-u', str(Path(__file__).resolve()), '--phase', phase]
    with log.open('w', encoding='utf-8') as stream:
        p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for line in p.stdout:
            stream.write(line)
            stream.flush()
            print(line, end='', flush=True)
        code = p.wait()
    if code:
        raise RuntimeError(f'{phase} exited {code}; {log}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['prepare', 'fit', 'evaluate'])
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
        old.fold_self_check()
        return
    OUT.mkdir(exist_ok=True)
    if args.phase:
        {'prepare': prepare, 'fit': fit, 'evaluate': evaluate}[args.phase]()
        return
    start = time.perf_counter()
    manifest = read(DATA/'manifest.json')
    assert manifest == read(SOURCE/'protocol.json')['dataset_manifest']
    protocol = {'date': '2026-12-06', 'dataset_manifest': manifest, 'reference': str(SOURCE/'both'),
        'new_features': NAMES, 'feature_gain': .25, 'main_sample_weight': None,
        'component_TFIDF': {'analyzer': 'char_wb', 'ngram_range': [1, 4], 'min_df': 2, 'max_features': 100000, 'sublinear_tf': True},
        'svm_both_levels': {'C': 1, 'class_weight': 'balanced', 'dual': False, 'tol': 1e-4, 'max_iter': 10000, 'seed': 42},
        'OOF': 'same three source/known-Western-component group folds as frozen baseline; fit vocabulary, IDF, classifier inside each training subset',
        'donors': 'K class1 exactly one endpoint surname candidate; W class2 exactly two words, last-only surname candidate; Roman noninitial body tokens',
        'component_weighting': 'one record per unique canonical token and class; conflicting tokens removed within fit subset only',
        'selection': 'validation macro-F1; exact tie reference; freeze before new common evaluation',
        'test_evaluation': 'one predeclared new ablation compared on common even if validation chooses reference; never reselect using common',
        'data_modified': False, 'new_external_dictionary': False, 'memory_monitoring': False,
        'test_history': 'previously inspected benchmark and errors; follow-up not blind',
        'lexical_limit': 'K component tokens may recur across unrelated source groups; not lexically disjoint K evaluation'}
    if (OUT/'protocol.json').exists():
        assert read(OUT/'protocol.json') == protocol
    save(OUT/'protocol.json', protocol)
    save(OUT/'environment.json', {'python': platform.python_version(), 'sklearn': sklearn.__version__, 'numpy': np.__version__, 'scipy': scipy.__version__})
    provenance = {'model_sha256': sha(SOURCE/'both/model.joblib'), 'vectorizer_sha256': sha(SOURCE/'both/vectorizer.joblib')}
    if (OUT/'provenance.json').exists():
        assert read(OUT/'provenance.json') == provenance
    save(OUT/'provenance.json', provenance)
    folder = OUT/'reference'
    folder.mkdir(exist_ok=True)
    for name in ['validation.json', 'common_metrics.json', 'common_predictions.jsonl', 'common_errors.json', 'common_verification.json']:
        shutil.copyfile(SOURCE/'both'/name, folder/name)
    errors = [r for r in read(folder/'common_errors.json') if r['pattern_class'] == 2 and r['predicted_class'] == 1]
    save(OUT/'reference_2_to_1.json', errors)
    if not (folder/'contributions.json').exists():
        save(folder/'contributions.json', contribution_audit(joblib.load(SOURCE/'both/model.joblib'), errors))
    if not (OUT/'prepare_complete.json').exists():
        run_child('prepare')
    if not (OUT/'component/fit_complete.json').exists():
        run_child('fit')
    assert read(OUT/'component/fit_complete.json')['sha256'] == sha(OUT/'component/model.joblib')
    validations = {m: read(OUT/m/'validation.json') for m in ['reference', 'component']}
    selected = 'component' if validations['component']['macro_f1'] > validations['reference']['macro_f1'] else 'reference'
    frozen = {'selected_variant': selected, 'validation': validations, 'test_used_for_selection': False}
    if (OUT/'selection_frozen.json').exists():
        assert read(OUT/'selection_frozen.json') == frozen
    else:
        save(OUT/'selection_frozen.json', frozen)
    print('SELECTION FROZEN', selected, flush=True)
    if not (OUT/'component/common_verification.json').exists() or not (OUT/'component/contributions.json').exists():
        run_child('evaluate')
    save(OUT/'comparison.json', {'protocol': protocol, 'selection': frozen,
        'common': {m: read(OUT/m/'common_metrics.json') for m in ['reference', 'component']},
        'total_seconds': time.perf_counter()-start})
    print('ALL COMPLETE', selected, round(time.perf_counter()-start, 1), flush=True)


if __name__ == '__main__':
    main()
