"""Recount selected common predictions and audit train-only repetition weights."""
from collections import Counter
from contextlib import ExitStack
from itertools import zip_longest
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
from others.svm_gain_weights import experiment as exp
from others.svm_kr3_revision import verify_results as aligned_verify
from others.svm_style_profiles.features import C_REGIONS


def main():
    out = exp.OUT
    d = exp.read(out / 'comparison.json')
    manifest = d['protocol']['dataset_manifest']
    for split, info in manifest['splits'].items():
        assert exp.sha(exp.DATA / f'{split}.jsonl') == info['sha256']
    assert exp.sha(exp.old.COMMON) == manifest['benchmarks'][0]['sha256']
    assert exp.sha(exp.SOURCE / 'both/model.joblib') == exp.read(out / 'reference/provenance.json')['model_sha256']
    modes = list(d['common'])
    aligned_verify.OUT = out
    comparison = aligned_verify.aligned(modes, 'common_predictions.jsonl', 'common')
    n = manifest['splits']['train']['rows']
    weights = np.memmap(out / 'sample_weights.bin', dtype=np.float64, mode='r', shape=(n,))
    labels = np.memmap(exp.SOURCE / 'labels.bin', dtype=np.int8, mode='r', shape=(n,))
    audit = exp.read(out / 'weight_audit.json')
    assert exp.sha(out / 'sample_weights.bin') == audit['sample_weights_sha256']
    counts, totals = Counter(), Counter()
    class_totals = np.zeros(3)
    profile = joblib.load(exp.SOURCE / 'both/vectorizer.joblib')
    oof = joblib.load(exp.SOURCE / 'oof_profiles.joblib')
    folds = np.memmap(exp.SOURCE / 'oof_folds.bin', dtype=np.int8, mode='r', shape=(n,))
    matrices = {gain: exp.load_cache(gain)[0] for gain in [.125, .25, .5]}
    samples = 0
    with (exp.DATA / 'train.jsonl').open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            c = row['pattern_class']
            assert c == labels[i] and np.isfinite(weights[i]) and weights[i] > 0
            key = exp.unit(row)
            counts[key] += 1
            totals[key] += float(weights[i])
            class_totals[c] += weights[i]
            if i % 100000 == 0:
                direct = profile.transform([row['text']], profile=oof[folds[i]])
                for gain, matrix in matrices.items():
                    expected = direct.copy()
                    expected.data[expected.indices >= exp.BASE_FEATURES] *= gain / .25
                    diff = matrix[i] - expected
                    assert not diff.nnz or np.max(np.abs(diff.data)) < 1e-12
                samples += 1
    assert i + 1 == n
    class_rows = np.bincount(labels, minlength=3)
    assert np.allclose(class_totals, class_rows, rtol=1e-10)
    roots = np.zeros(3)
    unit_kind_rows, unit_kind_mass = Counter(), Counter()
    for key, count in counts.items():
        roots[key[0]] += np.sqrt(count)
        category = f'{key[0]}:{key[1]}'
        unit_kind_rows[category] += count
        unit_kind_mass[category] += totals[key]
    for key, count in counts.items():
        expected = class_rows[key[0]] / roots[key[0]] * np.sqrt(count)
        assert np.isclose(totals[key], expected, rtol=1e-10)
    assert dict(Counter(str(k[0]) for k in counts)) == audit['units_by_class']
    for mode in list(exp.CONFIG)[1:]:
        folder = out / mode
        assert exp.sha(folder / 'model.joblib') == exp.read(folder / 'fit_complete.json')['model_sha256']
        val = exp.read(folder / 'validation.json')
        assert not val['convergence_warning']
        assert (val['gain'], val['weighted']) == exp.CONFIG[mode]
    frozen = out / 'selection_frozen.json'
    for mode in modes[1:]:
        assert frozen.stat().st_mtime < (out / mode / 'common_predictions.jsonl').stat().st_mtime
    stats = {m: {'real_errors': 0, 'region_rows': 0, 'region_errors': 0,
             'directions': Counter(), 'given_2_to_1': Counter()} for m in modes}
    changes = {m: {'corrected': [], 'regressed': []} for m in modes[1:]}
    with ExitStack() as stack:
        files = [stack.enter_context((out / m / 'common_predictions.jsonl').open(encoding='utf-8')) for m in modes]
        for lines in zip_longest(*files):
            records = [json.loads(line) for line in lines]
            ref = records[0]
            for mode, row in zip(modes, records):
                y, pred = row['pattern_class'], row['predicted_class']
                wrong = y != pred
                s = stats[mode]
                s['real_errors'] += int(wrong and not row['is_synthetic'])
                if row.get('country') in C_REGIONS:
                    s['region_rows'] += 1
                    s['region_errors'] += int(wrong)
                if wrong:
                    s['directions'][f'{y}->{pred}'] += 1
                    if y == 2 and pred == 1:
                        s['given_2_to_1'][row.get('aug_given', 'from_source')] += 1
                if mode != 'reference':
                    kind = 'corrected' if not wrong and ref['predicted_class'] != y else 'regressed' if wrong and ref['predicted_class'] == y else None
                    if kind:
                        changes[mode][kind].append({**row, 'reference_predicted_class': ref['predicted_class']})
    for mode, entries in changes.items():
        for kind, rows in entries.items():
            assert len(rows) == comparison['vs_reference'][mode][kind]
        exp.save(out / mode / 'common_changes_vs_reference.json', entries)
    exp.self_check()
    result = {'source_hashes': 'unchanged', 'reference_hash': 'unchanged',
              'train_rows_checked': n, 'all_weights_positive_finite': True,
              'unit_weight_formula_and_class_mass': 'pass', 'OOF_CSR_sample_rows': samples,
              'unit_kind_rows': unit_kind_rows, 'unit_kind_weight_mass': unit_kind_mass,
              'selection_precedes_new_test': True, 'common': comparison, 'diagnostics': stats}
    exp.save(out / 'verification.json', result)
    print('FINAL VERIFICATION PASS', n, comparison['rows'], samples, flush=True)


if __name__ == '__main__':
    main()
