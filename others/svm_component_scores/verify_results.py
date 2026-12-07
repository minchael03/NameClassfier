"""Independent corpus recount, fold/token fitting audit and saved common-result checks."""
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
from others.svm_component_scores import experiment as exp
from others.svm_component_scores.features import donor, training_tokens, self_check
from others.svm_kr3_revision import verify_results as aligned_verify
from others.svm_style_profiles.features import C_REGIONS


def main():
    out = exp.OUT
    d = exp.read(out/'comparison.json')
    manifest = d['protocol']['dataset_manifest']
    for split, info in manifest['splits'].items():
        assert exp.sha(exp.DATA/f'{split}.jsonl') == info['sha256']
    assert exp.sha(exp.COMMON) == manifest['benchmarks'][0]['sha256']
    provenance = exp.read(out/'provenance.json')
    for name in ['model', 'vectorizer']:
        assert exp.sha(exp.SOURCE/'both'/f'{name}.joblib') == provenance[f'{name}_sha256']
    n = manifest['splits']['train']['rows']
    folds = exp.old.FoldMap(exp.read(exp.SOURCE/'fold_components.json'))
    assignment = np.memmap(exp.SOURCE/'oof_folds.bin', dtype=np.int8, mode='r', shape=(n,))
    labels = np.memmap(exp.SOURCE/'labels.bin', dtype=np.int8, mode='r', shape=(n,))
    raw = np.memmap(out/'oof_component.bin', dtype=np.float64, mode='r', shape=(n, 2))
    scorers = [joblib.load(out/f'aux_{i}.joblib') for i in range(3)]
    old_profiles = joblib.load(exp.SOURCE/'oof_profiles.joblib')
    wrapper = joblib.load(out/'component/vectorizer.joblib')
    x, _, meta = exp.load_cache()
    prefix, _, _ = exp.old.load_cache('both')
    corpus = [[set(), set()] for _ in range(3)]
    counts, samples = Counter(), 0
    totals, squares = np.zeros(2), np.zeros(2)
    with (exp.DATA/'train.jsonl').open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            r = json.loads(line)
            fold = folds.fold(r['group_id'])
            assert assignment[i] == fold and labels[i] == r['pattern_class']
            assert np.isfinite(raw[i]).all()
            totals += raw[i]
            squares += raw[i]*raw[i]
            item = donor(r, wrapper.base.surnames)
            if item:
                kind, tokens = item
                corpus[fold][kind].update(tokens)
                counts[f'donor_rows_{kind}'] += 1
            if i % 100000 == 0:
                expected_raw = scorers[fold].features([r['text']], wrapper.base.surnames)[0]
                assert np.array_equal(raw[i], expected_raw)
                direct = wrapper.transform([r['text']], auxiliary=scorers[fold], profile=old_profiles[fold])
                diff = x[i]-direct
                assert not diff.nnz or np.max(np.abs(diff.data)) < 1e-12
                diff = x[i, :meta['prefix_features']]-prefix[i]
                assert not diff.nnz
                samples += 1
    assert i+1 == n
    saved = exp.read(out/'component_corpus.json')
    assert [[sorted(s) for s in pair] for pair in corpus] == saved
    audit = exp.read(out/'component_audit.json')
    assert all(counts[k] == audit[k] for k in counts)
    expected_scale = np.maximum(np.sqrt(np.maximum(squares/n-(totals/n)**2, 0)), .05)
    assert np.allclose(expected_scale, wrapper.scale, rtol=1e-10, atol=1e-12)
    notes = exp.read(out/'auxiliary_fits.json')
    aux_checks = {}
    for excluded in [0, 1, 2, None]:
        name = 'full' if excluded is None else str(excluded)
        pair, ambiguity = training_tokens(corpus, excluded)
        assert exp.read(out/f'aux_{name}_tokens.json') == {'K': pair[0], 'W': pair[1], 'ambiguous_removed': ambiguity}
        assert notes[name]['sha256'] == exp.sha(out/f'aux_{name}.joblib') and not notes[name]['convergence_warning']
        scorer = joblib.load(out/f'aux_{name}.joblib')
        # Refit only the unsupervised TF-IDF on the declared training tokens to audit vocabulary/IDF.
        v = exp.token_vectorizer().fit(pair[0]+pair[1])
        assert np.array_equal(v.get_feature_names_out(), scorer.vectorizer.get_feature_names_out())
        assert np.allclose(v.idf_, scorer.vectorizer.idf_, rtol=0, atol=1e-12)
        assert scorer.classifier.get_params() == exp.linear_svm().get_params()
        assert list(scorer.classifier.classes_) == [0, 1]
        aux_checks[name] = {'fit_subset_tokens': 'pass', 'vocabulary_IDF_train_subset_only': 'pass',
                            'types_K_W': list(map(len, pair))}
    assert exp.sha(out/'component/model.joblib') == exp.read(out/'component/fit_complete.json')['sha256']
    assert not exp.read(out/'component/validation.json')['convergence_warning']
    assert (out/'selection_frozen.json').stat().st_mtime < (out/'component/common_predictions.jsonl').stat().st_mtime
    aligned_verify.OUT = out
    paired = aligned_verify.aligned(['reference', 'component'], 'common_predictions.jsonl', 'common')
    stats = {m: {'real_errors': 0, 'region_rows': 0, 'region_errors': 0,
                'directions': Counter(), 'given_2_to_1': Counter()} for m in ['reference', 'component']}
    changes = {'corrected': [], 'regressed': []}
    with ExitStack() as stack:
        files = [stack.enter_context((out/m/'common_predictions.jsonl').open(encoding='utf-8')) for m in stats]
        for lines in zip_longest(*files):
            records = [json.loads(line) for line in lines]
            reference = records[0]
            for mode, r in zip(stats, records):
                y, pred = r['pattern_class'], r['predicted_class']
                wrong = y != pred
                s = stats[mode]
                s['real_errors'] += int(wrong and not r['is_synthetic'])
                if r.get('country') in C_REGIONS:
                    s['region_rows'] += 1
                    s['region_errors'] += int(wrong)
                if wrong:
                    s['directions'][f'{y}->{pred}'] += 1
                    if y == 2 and pred == 1:
                        s['given_2_to_1'][r.get('aug_given', 'from_source')] += 1
                if mode == 'component':
                    kind = 'corrected' if not wrong and reference['predicted_class'] != y else 'regressed' if wrong and reference['predicted_class'] == y else None
                    if kind:
                        changes[kind].append({**r, 'reference_predicted_class': reference['predicted_class']})
    for kind, records in changes.items():
        assert len(records) == paired['vs_reference']['component'][kind]
    exp.save(out/'component/common_changes_vs_reference.json', changes)
    for mode, path in [('reference', exp.SOURCE/'both/model.joblib'), ('component', out/'component/model.joblib')]:
        records = exp.read(out/'reference_2_to_1.json')
        expected = exp.contribution_audit(joblib.load(path), records)
        assert expected == exp.read(out/mode/'contributions.json')
    self_check()
    exp.old.fold_self_check()
    exp.save(out/'verification.json', {'source_hashes': 'unchanged', 'reference_hashes': 'unchanged',
        'all_train_rows_fold_label_and_finite_raw_checked': n, 'OOF_CSR_and_prefix_sample_rows': samples,
        'scaling_OOF_only': 'pass', 'auxiliary_fit_audits': aux_checks,
        'selection_precedes_common': True, 'common': paired, 'diagnostics': stats,
        'contribution_sum_and_recompute': 'pass', 'reference_gap_cases': len(records)})
    print('FINAL VERIFICATION PASS', n, paired['rows'], samples, flush=True)


if __name__ == '__main__':
    main()
