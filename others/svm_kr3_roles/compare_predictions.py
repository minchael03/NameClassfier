"""Verify row alignment and collect baseline corrections/regressions."""
from collections import Counter
from contextlib import ExitStack
from itertools import zip_longest
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/svm_kr3_roles'


def main():
    summary=json.loads((OUT/'comparison.json').read_text(encoding='utf-8'))
    counts={m:Counter() for m in ['position','roles']}
    examples={m:{'corrected':[],'regressed':[]} for m in counts}
    confusion={m:[[0]*3 for _ in range(3)] for m in counts}
    with ExitStack() as stack:
        paths=[ROOT/'outputs/svm_kr3/test_predictions.jsonl',
               *[OUT/m/'test_predictions.jsonl' for m in counts]]
        streams=[stack.enter_context(p.open(encoding='utf-8')) for p in paths]
        for n,lines in enumerate(zip_longest(*streams),1):
            assert all(line is not None for line in lines),'Different prediction lengths'
            baseline,*variants=[json.loads(line) for line in lines]
            for mode,r in zip(counts,variants):
                original={k:v for k,v in baseline.items() if k not in ['predicted_class','svm_margins','margin_gap']}
                current={k:v for k,v in r.items() if k not in ['predicted_class','svm_margins','margin_gap']}
                assert original==current and r['test_line']==n
                y=r['pattern_class'];old=baseline['predicted_class'];new=r['predicted_class']
                confusion[mode][y][new]+=1
                kind=('both_correct' if old==y else 'corrected') if new==y else ('regressed' if old==y else 'both_wrong')
                counts[mode][kind]+=1
                if old!=new:counts[mode]['prediction_changed']+=1
                if kind in examples[mode] and len(examples[mode][kind])<6:
                    examples[mode][kind].append({'test_line':n,'text':r['text'],'truth':y,
                        'baseline':old,'prediction':new,'is_synthetic':r['is_synthetic'],
                        'class_basis':r['class_basis']})
    for mode in counts:
        result=summary['variants'][mode]
        assert confusion[mode]==result['test']['confusion_matrix']
        assert counts[mode]['regressed']+counts[mode]['both_wrong']==result['error_count']
        assert sum(counts[mode][k] for k in ['both_correct','corrected','regressed','both_wrong'])==n==result['test']['n']
        assert (OUT/'selection_frozen.json').stat().st_mtime<(OUT/mode/'test_predictions.jsonl').stat().st_mtime
    result={'rows':n,'all_original_test_fields_aligned':True,'confusion_and_errors_recomputed':True,
        'selection_file_precedes_test_predictions':True,'vs_baseline':{k:dict(v) for k,v in counts.items()},
        'examples_first_in_test_order':examples}
    (OUT/'comparison_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
