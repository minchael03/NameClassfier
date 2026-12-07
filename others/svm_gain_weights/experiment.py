"""Fixed 3x2 gain/repetition-weight ablation; validation selects before common test."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from others.svm_style_profiles import experiment as old
from others.svm_style_profiles.features import roman_word
from others.svm_gain_weights.features import GainVectorizer

OUT = ROOT / 'outputs/svm_gain_weights_20261204'
SOURCE = old.OUT
DATA = old.DATA
BASE_FEATURES = 332772
CONFIG = {'reference': (.25, False), 'g0125': (.125, False), 'g0500': (.5, False),
          'w0125': (.125, True), 'w0250': (.25, True), 'w0500': (.5, True)}
read, save, sha = old.read, old.save, old.sha


def unit(row):
    # Only train metadata: each A2 given component is a repetition unit.
    given = roman_word(row.get('aug_given', ''))
    if row['pattern_class'] == 2 and row.get('class_basis') == 'A2_synthetic_western_given_korean_surname' and given:
        return (2, 'given', given)
    return (row['pattern_class'], 'group', row['group_id'])


def weight_scales(counts):
    rows = Counter()
    roots = Counter()
    for key, count in counts.items():
        rows[key[0]] += count
        roots[key[0]] += np.sqrt(count)
    return {c: rows[c] / roots[c] for c in rows}


def self_check():
    counts = Counter({(0, 'group', 'a'): 4, (0, 'group', 'b'): 1,
                      (1, 'group', 'c'): 2})
    scales = weight_scales(counts)
    for c in [0, 1]:
        total = sum(n * scales[c] / np.sqrt(n) for k, n in counts.items() if k[0] == c)
        assert np.isclose(total, sum(n for k, n in counts.items() if k[0] == c))
    assert scales[0] / np.sqrt(4) < scales[0]
    a = {'pattern_class': 2, 'class_basis': 'A2_synthetic_western_given_korean_surname',
         'aug_given': 'Dániel', 'group_id': 'x'}
    assert unit(a) == unit({**a, 'group_id': 'y', 'text': 'unread'})
    assert unit({**a, 'class_basis': 'other'}) != unit(a)
    class Toy:
        def transform(self, texts):
            return csr_matrix([[1., 2., 3.]])
    assert np.array_equal(GainVectorizer(Toy(), .25, 2).transform(['x']).toarray(), [[1, 2, 3]])
    assert np.array_equal(GainVectorizer(Toy(), .5, 2).transform(['x']).toarray(), [[1, 2, 6]])
    try:
        GainVectorizer(Toy(), 0, 2)
    except ValueError:
        pass
    else:
        raise AssertionError('invalid gain accepted')
    print('SELF CHECK PASS: class mass, repetition attenuation, train unit, gain scope, invalid gain', flush=True)


def prepare():
    self_check()
    manifest = read(DATA / 'manifest.json')
    assert manifest == read(SOURCE / 'protocol.json')['dataset_manifest']
    counts = Counter()
    digest = hashlib.sha256()
    with (DATA / 'train.jsonl').open('rb') as stream:
        for i, line in enumerate(stream):
            digest.update(line)
            counts[unit(json.loads(line))] += 1
    assert digest.hexdigest() == manifest['splits']['train']['sha256']
    n = i + 1
    assert n == manifest['splits']['train']['rows']
    scales = weight_scales(counts)
    weights = np.memmap(OUT / 'sample_weights.bin', dtype=np.float64, mode='w+', shape=(n,))
    labels = np.memmap(SOURCE / 'labels.bin', dtype=np.int8, mode='r', shape=(n,))
    sums = np.zeros(3)
    minima = np.full(3, np.inf)
    maxima = np.zeros(3)
    with (DATA / 'train.jsonl').open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            key = unit(row)
            c = row['pattern_class']
            assert c == labels[i]
            w = scales[c] / np.sqrt(counts[key])
            weights[i] = w
            sums[c] += w
            minima[c] = min(minima[c], w)
            maxima[c] = max(maxima[c], w)
    weights.flush()
    expected = np.bincount(labels, minlength=3)
    assert np.allclose(sums, expected, rtol=1e-10)
    save(OUT / 'weight_audit.json', {'rows': n, 'units_by_class': dict(Counter(k[0] for k in counts)),
         'rows_by_class': expected.tolist(), 'weight_sums_by_class': sums.tolist(),
         'weight_min_by_class': minima.tolist(), 'weight_max_by_class': maxima.tolist(),
         'class_scales': scales, 'sample_weights_sha256': sha(OUT / 'sample_weights.bin'),
         'formula': 'class_scale / sqrt(unit_row_count); class_scale=N_class/sum_unit(sqrt(count))'})
    del counts, weights, labels
    gc.collect()
    x, _, meta = old.load_cache('both')
    checks = []
    for gain in [.125, .5]:
        path = OUT / f'gain_{gain}.bin'
        with path.open('wb') as stream:
            for start in range(0, meta['nnz'], 1000000):
                values = np.array(x.data[start:start + 1000000])
                mask = x.indices[start:start + len(values)] >= BASE_FEATURES
                values[mask] *= gain / .25
                values.tofile(stream)
        changed = np.memmap(path, dtype=np.float64, mode='r', shape=(meta['nnz'],))
        for row in [0, 10000, 500000, 2500000, n - 1]:
            a, b = x.indptr[row:row + 2]
            expected_values = np.array(x.data[a:b])
            expected_values[x.indices[a:b] >= BASE_FEATURES] *= gain / .25
            assert np.array_equal(changed[a:b], expected_values)
            checks.append({'gain': gain, 'row': row, 'parity': 'pass'})
        del changed
    save(OUT / 'prepare_complete.json', {'train_sha256': manifest['splits']['train']['sha256'],
         'gain_cache_checks': checks, 'cache_meta': meta})
    print('PREPARE COMPLETE', n, flush=True)


def load_cache(gain):
    x, y, meta = old.load_cache('both')
    if gain != .25:
        values = np.memmap(OUT / f'gain_{gain}.bin', dtype=np.float64, mode='r', shape=(meta['nnz'],))
        x = csr_matrix((values, x.indices, x.indptr), shape=x.shape, copy=False)
    return x, y, meta


def fit(mode):
    gain, weighted = CONFIG[mode]
    folder = OUT / mode
    folder.mkdir(exist_ok=True)
    x, y, meta = load_cache(gain)
    sample_weights = np.memmap(OUT / 'sample_weights.bin', dtype=np.float64, mode='r', shape=y.shape) if weighted else None
    v = GainVectorizer(joblib.load(SOURCE / 'both/vectorizer.joblib'), gain, BASE_FEATURES)
    model = LinearSVC(C=1, class_weight='balanced', dual=False, tol=1e-4, max_iter=10000, random_state=42, verbose=1)
    print('FIT START', mode, gain, weighted, flush=True)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(x, y, sample_weight=sample_weights)
    assert not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    seconds = time.perf_counter() - start
    del x, y, sample_weights
    gc.collect()
    ys, predictions = [], []
    for rows in old.base.batches(DATA / 'validation.jsonl', size=10000):
        ys.extend(r['pattern_class'] for r in rows)
        predictions.extend(model.predict(v.transform([r['text'] for r in rows])).tolist())
    result = {'mode': mode, 'gain': gain, 'weighted': weighted, 'fit_seconds': seconds,
              'iterations': int(model.n_iter_), 'convergence_warning': False,
              **meta, **old.base.metric(np.array(ys), np.array(predictions))}
    save(folder / 'validation.json', result)
    joblib.dump({'vectorizer': v, 'classifier': model, 'config': result, 'classes': [0, 1, 2]}, folder / 'model.joblib', compress=3)
    save(folder / 'fit_complete.json', {'model_sha256': sha(folder / 'model.joblib')})
    print('FIT COMPLETE', mode, result['macro_f1'], seconds, flush=True)


def evaluate(mode):
    old.previous.OUT = OUT
    old.previous.common_evaluate(joblib.load(OUT / mode / 'model.joblib'), OUT / mode)


def run_child(phase, mode=None):
    command = [sys.executable, '-u', str(Path(__file__).resolve()), '--phase', phase]
    if mode:
        command += ['--model', mode]
    log = OUT / 'logs' / f'{phase}_{mode or "shared"}.log'
    log.parent.mkdir(exist_ok=True)
    with log.open('w', encoding='utf-8') as stream:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for line in process.stdout:
            stream.write(line)
            stream.flush()
            print(line, end='', flush=True)
        code = process.wait()
    if code:
        raise RuntimeError(f'{phase} {mode}: exit {code}; {log}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['prepare', 'fit', 'evaluate'])
    parser.add_argument('--model', choices=list(CONFIG))
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    OUT.mkdir(exist_ok=True)
    if args.phase:
        if args.phase == 'prepare':
            prepare()
        elif args.phase == 'fit':
            fit(args.model)
        else:
            evaluate(args.model)
        return
    start = time.perf_counter()
    protocol = {'date': '2026-12-04', 'dataset_manifest': read(DATA / 'manifest.json'),
        'reference': str(SOURCE / 'both'), 'candidates': CONFIG,
        'weight_formula': 'class-normalized inverse sqrt of train unit row count',
        'unit': 'class2 A2 with aug_given: canonical aug_given; all others: (class, group_id)',
        'selection': 'validation macro-F1; exact ties reference then unweighted then closest gain to .25',
        'test_evaluations': 'reference plus validation-selected gain-only, weight-only, and overall winners; unique models only',
        'svm': {'C': 1, 'class_weight': 'balanced', 'dual': False, 'tol': 1e-4, 'max_iter': 10000, 'seed': 42},
        'new_profile_fitting': False, 'memory_monitoring': False,
        'test_history': 'previously inspected fixed common benchmark; not blind',
        'data_modified': False, 'external_dictionary': False}
    # JSON round trip makes tuple/list comparisons identical on resume.
    protocol = json.loads(json.dumps(protocol))
    assert protocol['dataset_manifest'] == read(SOURCE / 'protocol.json')['dataset_manifest']
    if (OUT / 'protocol.json').exists():
        assert read(OUT / 'protocol.json') == protocol
    save(OUT / 'protocol.json', protocol)
    folder = OUT / 'reference'
    folder.mkdir(exist_ok=True)
    for name in ['validation.json', 'common_metrics.json', 'common_predictions.jsonl', 'common_errors.json', 'common_verification.json']:
        shutil.copyfile(SOURCE / 'both' / name, folder / name)
    save(folder / 'provenance.json', {'model_sha256': sha(SOURCE / 'both/model.joblib')})
    if not (OUT / 'prepare_complete.json').exists():
        run_child('prepare')
    for mode in list(CONFIG)[1:]:
        marker = OUT / mode / 'fit_complete.json'
        if not marker.exists():
            run_child('fit', mode)
        else:
            assert read(marker)['model_sha256'] == sha(OUT / mode / 'model.joblib')
    validations = {m: read(OUT / m / 'validation.json') for m in CONFIG}
    def choose(modes):
        return max(modes, key=lambda m: (validations[m]['macro_f1'], m == 'reference',
                   not CONFIG[m][1], -abs(CONFIG[m][0] - .25)))
    winners = {'gain_only': choose(['reference', 'g0125', 'g0500']),
               'weight_only': choose(['reference', 'w0250']), 'overall': choose(list(CONFIG))}
    frozen = {'winners': winners, 'validation': validations, 'test_used_for_selection': False}
    if (OUT / 'selection_frozen.json').exists():
        assert read(OUT / 'selection_frozen.json') == frozen
    else:
        save(OUT / 'selection_frozen.json', frozen)
    print('SELECTION FROZEN', winners, flush=True)
    selected = ['reference', *sorted(set(winners.values()) - {'reference'})]
    for mode in selected[1:]:
        if not (OUT / mode / 'common_verification.json').exists():
            run_child('evaluate', mode)
    save(OUT / 'comparison.json', {'protocol': protocol, 'selection': frozen,
         'common': {m: read(OUT / m / 'common_metrics.json') for m in selected},
         'total_seconds': time.perf_counter() - start})
    print('ALL COMPLETE', winners, round(time.perf_counter() - start, 1), flush=True)


if __name__ == '__main__':
    main()
