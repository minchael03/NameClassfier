"""Independent saved-result recount, row alignment and source fingerprint checks."""
from collections import Counter
from contextlib import ExitStack
import hashlib
from itertools import zip_longest
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/svm_kr3_revision_20261204'
DATA=ROOT/'data/names-v004-kr3'
MODES=['baseline','roles','roles_last']


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def original(r):return {k:v for k,v in r.items() if k not in ['predicted_class','svm_margins','margin_gap']}
def sha(p):
    digest=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):digest.update(b)
    return digest.hexdigest()


def aligned(modes,file,scope):
    cms={m:[[0]*3 for _ in range(3)] for m in modes}
    counts={m:Counter(dict.fromkeys(['both_correct','corrected','regressed','both_wrong'],0)) for m in modes[1:]}
    examples={m:[] for m in modes[1:]}
    wrong_lines={m:set() for m in modes}
    with ExitStack() as stack:
        streams=[stack.enter_context((OUT/m/file).open(encoding='utf-8')) for m in modes]
        for n,lines in enumerate(zip_longest(*streams),1):
            assert all(x is not None for x in lines)
            records=[json.loads(x) for x in lines];first=records[0]
            for mode,r in zip(modes,records):
                assert original(first)==original(r) and r['test_line']==n
                y=r['pattern_class'];pp=r['predicted_class'];cms[mode][y][pp]+=1
                if y!=pp:wrong_lines[mode].add(n)
                if mode!=modes[0]:
                    old=first['predicted_class'];kind=('both_correct' if old==y else 'corrected') if pp==y else ('regressed' if old==y else 'both_wrong')
                    counts[mode][kind]+=1
                    if kind in ['corrected','regressed'] and len(examples[mode])<8:
                        examples[mode].append({'kind':kind,'text':r['text'],'truth':y,'reference':old,'prediction':pp,'test_line':n})
    for mode in modes:
        result=read(OUT/mode/('common_metrics.json' if scope=='common' else 'metrics.json'))
        expected=result['all' if scope=='common' else 'test']
        assert cms[mode]==expected['confusion_matrix'] and n==expected['n']
        errors=read(OUT/mode/('common_errors.json' if scope=='common' else 'test_errors.json'))
        assert len(errors)==sum(sum(row)-row[i] for i,row in enumerate(cms[mode]))
        assert all(e['pattern_class']!=e['predicted_class'] for e in errors)
        assert len({e['test_line'] for e in errors})==len(errors)
        assert {e['test_line'] for e in errors}==wrong_lines[mode]
    return {'rows':n,'original_fields_and_order':'pass','confusion_and_error_counts':'pass',
        'reference':modes[0],'vs_reference':{m:dict(c) for m,c in counts.items()},'first_examples':examples}


def main():
    d=read(OUT/'comparison.json');manifest=d['protocol']['dataset_manifest'];checks={}
    for split,v in manifest['splits'].items():
        assert sha(DATA/f'{split}.jsonl')==v['sha256'];checks[split]='sha256 unchanged'
    common=DATA/'testsets/kr3-common-v1/test.jsonl'
    assert sha(common)==manifest['benchmarks'][0]['sha256'];checks['common']='sha256 matches frozen manifest'
    internal=aligned(MODES,'test_predictions.jsonl','internal')
    common_check=aligned(['old_roles','old_baseline',*MODES],'common_predictions.jsonl','common')
    light=aligned(['roles','roles_last'],'common_predictions.jsonl','common')
    legacy_parity={}
    for mode,path in [('old_baseline',ROOT/'outputs/svm_kr3/test_predictions.jsonl'),
                      ('old_roles',ROOT/'outputs/svm_kr3_roles/roles/test_predictions.jsonl')]:
        with (OUT/mode/'common_predictions.jsonl').open(encoding='utf-8') as f:
            expected={(r['text'],r['pattern_class']):r['predicted_class'] for r in map(json.loads,f)}
        matched=set()
        with path.open(encoding='utf-8') as f:
            for line in f:
                r=json.loads(line);key=(r['text'],r['pattern_class'])
                if key in expected:
                    assert r['predicted_class']==expected[key];matched.add(key)
        assert len(matched)==len(expected)==30000
        legacy_parity[mode]={'previous_test_exposure_rows':len(matched),'old_prediction_parity':'pass'}
    frozen=OUT/'selection_frozen.json'
    for mode in MODES:
        assert frozen.stat().st_mtime<(OUT/mode/'test_predictions.jsonl').stat().st_mtime
        assert d['models'][mode]['validation']['train_sha256']==manifest['splits']['train']['sha256']
    result={'source_files':checks,'internal':internal,'common_vs_old_roles':common_check,
        'light_vs_full_roles':light,'legacy_prediction_parity':legacy_parity,
        'selection_precedes_new_test_predictions':True}
    (OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('FINAL VERIFICATION PASS',internal['rows'],common_check['rows'])


if __name__=='__main__':main()
