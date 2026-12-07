"""Independently check saved splits, prediction counts and reloaded model outputs."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np

from train_evaluate import normalize

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/svm'


def main():
    metrics = json.loads((OUT/'metrics.json').read_text(encoding='utf-8'))
    frozen = json.loads((OUT/'selection_frozen.json').read_text(encoding='utf-8'))
    family = frozen['selected_family']
    keys, qids = defaultdict(set), defaultdict(set)
    with (OUT/'split_manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            keys[r['split']].add(r['group_key'])
            qids[r['split']].add(r['qid'])
    for a, b in [('train','dev'),('train','test'),('dev','test')]:
        assert not keys[a] & keys[b]
        assert not qids[a] & qids[b]
    for filename, label, prediction, expected in [
        ('wikidata_predictions.csv', 'label', 'prediction', metrics['wikidata'][family]['f1']),
        ('pcss_predictions.csv', 'llm_label', 'svm_label', metrics['pcss'][family]['all_scored']['f1'])]:
        counts = Counter()
        sample = []
        with (OUT/filename).open(encoding='utf-8-sig', newline='') as f:
            for i, r in enumerate(csv.DictReader(f)):
                counts[(int(r[label]), int(r[prediction]))] += 1
                if i % 5000 == 0:
                    sample.append(r)
        assert sum(counts.values()) == expected['n']
        assert [counts[0,0], counts[0,1], counts[1,0], counts[1,1]] == [
            expected['tn'], expected['fp'], expected['fn'], expected['tp']]
        bundle = joblib.load(OUT/f'{family}.joblib')
        x = bundle['vectorizer'].transform([normalize(r['name']) for r in sample])
        scores = bundle['calibrated'].predict_proba(x)[:,1]
        score_column = 'score' if filename.startswith('wikidata') else 'svm_score'
        assert np.allclose(scores, [float(r[score_column]) for r in sample], atol=1e-12)
        print(filename, 'counts and reloaded predictions OK', dict(counts))
    assert len(list(csv.DictReader((OUT/'experiments.csv').open(encoding='utf-8-sig')))) == 18
    assert (OUT/'selection_frozen.json').stat().st_mtime <= (OUT/'wikidata_predictions.csv').stat().st_mtime
    assert (OUT/'selection_frozen.json').stat().st_mtime <= (OUT/'pcss_predictions.csv').stat().st_mtime
    checks = {'split_group_and_qid_overlap': 0, 'candidate_count': 18,
              'saved_prediction_confusion_counts': 'pass',
              'model_reload_prediction_parity': 'pass',
              'selection_saved_before_final_predictions': 'pass'}
    (OUT/'verification.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    print('Verification passed')


if __name__ == '__main__':
    main()
