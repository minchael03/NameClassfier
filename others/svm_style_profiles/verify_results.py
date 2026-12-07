"""Verify row-aligned comparisons and audit every training row's OOF assignment."""
from collections import Counter
from contextlib import ExitStack
from itertools import zip_longest
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
from others.svm_style_profiles import experiment as exp
from others.svm_style_profiles.features import C_REGIONS,donor,roman_word
from others.svm_kr3_revision import verify_results as old_verify

OUT=exp.OUT;DATA=exp.DATA;MODES=['reference',*exp.MODES]


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def main():
    protocol=read(OUT/'protocol.json');manifest=protocol['dataset_manifest'];sources={}
    for split,value in manifest['splits'].items():
        assert exp.sha(DATA/f'{split}.jsonl')==value['sha256'];sources[split]='sha256 unchanged'
    assert exp.sha(exp.COMMON)==manifest['benchmarks'][0]['sha256'];sources['common']='sha256 unchanged'
    provenance=read(OUT/'reference/provenance.json')
    assert exp.sha(Path(provenance['model_path']))==provenance['model_sha256']
    old_verify.OUT=OUT
    comparison=old_verify.aligned(MODES,'common_predictions.jsonl','common')
    fit=read(OUT/'profile_fit.json');audit=read(OUT/'train_profile_audit.json')
    folds=exp.FoldMap(read(OUT/'fold_components.json'));bank=set(read(exp.REFERENCE/'surname_candidates.json')['surnames'])
    n=manifest['splits']['train']['rows']
    assigned=np.memmap(OUT/'oof_folds.bin',dtype=np.int8,mode='r',shape=(n,))
    raw=np.memmap(OUT/'oof_raw.bin',dtype=np.float64,mode='r',shape=(n,6))
    labels=np.memmap(OUT/'labels.bin',dtype=np.int8,mode='r',shape=(n,))
    profiles=joblib.load(OUT/'oof_profiles.joblib');full=joblib.load(OUT/'full_profile.joblib')
    by_fold=np.zeros((3,3),dtype=np.int64);keys=[set(),set(),set()];given_fold={};sampled=0
    models={m:exp.load_cache(m)[0] for m in exp.MODES}
    wrappers={m:joblib.load(OUT/m/'vectorizer.joblib') for m in exp.MODES}
    with (DATA/'train.jsonl').open('rb') as f:
        for i,line in enumerate(f):
            r=json.loads(line);fold=folds.fold(r['group_id'])
            assert fold==assigned[i] and r['pattern_class']==labels[i]
            item=donor(r,bank)
            if item:
                kind,tokens,key=item;by_fold[fold,kind]+=1;keys[kind].add(key)
                if kind==2:
                    if key in given_fold:assert given_fold[key]==fold
                    given_fold[key]=fold
            if r.get('aug_given') and (given:=roman_word(r['aug_given'])):
                if given in given_fold:assert given_fold[given]==fold
                given_fold[given]=fold
            if i%50000==0:
                assert np.array_equal(raw[i],profiles[fold].features([r['text']],bank)[0])
                for mode in exp.MODES:
                    expected=wrappers[mode].transform([r['text']],profile=profiles[fold])
                    diff=models[mode][i]-expected
                    assert not diff.nnz or np.max(np.abs(diff.data))<1e-12
                sampled+=1
    assert i+1==n and by_fold.tolist()==fit['donor_rows_by_fold_K_C_W']
    assert [len(k) for k in keys]==audit['unique_donor_keys']
    assert all(not np.array_equal(p.log_probs,full.log_probs) for p in profiles)
    # Conditional-exclusion and feature-subset checks are meaningful runnable regression checks.
    exp.self_check();exp.fold_self_check()
    frozen=OUT/'selection_frozen.json'
    for mode in exp.MODES:
        assert frozen.stat().st_mtime<(OUT/mode/'common_predictions.jsonl').stat().st_mtime
        assert exp.sha(OUT/mode/'model.joblib')==read(OUT/mode/'fit_complete.json')['model_sha256']
    stats={m:{'real_errors':0,'region_rows':0,'region_errors':0,'region_0_to_1':0,
        'region_0_to_2':0,'directions':Counter(),'class2_styles':Counter(),'given_errors':Counter()} for m in MODES}
    examples={m:{'corrected':[],'regressed':[]} for m in exp.MODES};given_totals=Counter()
    changes={m:{'corrected':[],'regressed':[]} for m in exp.MODES}
    with ExitStack() as stack:
        files=[stack.enter_context((OUT/m/'common_predictions.jsonl').open(encoding='utf-8')) for m in MODES]
        for lines in zip_longest(*files):
            records=[json.loads(s) for s in lines];reference=records[0]
            if reference['pattern_class']==2 and reference.get('aug_given'):given_totals[reference['aug_given']]+=1
            for m,r in zip(MODES,records):
                y=r['pattern_class'];pred=r['predicted_class'];wrong=y!=pred;s=stats[m]
                s['real_errors']+=int(wrong and not r['is_synthetic'])
                if r.get('country') in C_REGIONS:
                    s['region_rows']+=1;s['region_errors']+=int(wrong)
                    s['region_0_to_1']+=int(y==0 and pred==1);s['region_0_to_2']+=int(y==0 and pred==2)
                if wrong:
                    s['directions'][f'{y}->{pred}']+=1
                    if y==2:
                        s['class2_styles'][r.get('aug_style','from_source')]+=1
                        if r.get('aug_given'):s['given_errors'][r['aug_given']]+=1
                if m!='reference':
                    kind='corrected' if not wrong and reference['predicted_class']!=y else 'regressed' if wrong and reference['predicted_class']==y else None
                    if kind:
                        changes[m][kind].append({**r,'reference_predicted_class':reference['predicted_class']})
                    if kind and len(examples[m][kind])<3:
                        examples[m][kind].append({'text':r['text'],'truth':y,'reference':reference['predicted_class'],
                            'prediction':pred,'test_line':r['test_line'],'class_basis':r['class_basis'],
                            'country':r.get('country'),'is_synthetic':r['is_synthetic'],
                            'raw_full_profile_features':full.features([r['text']],bank)[0].tolist()})
    for m in exp.MODES:
        for kind,rows in changes[m].items():
            assert len(rows)==comparison['vs_reference'][m][kind]
        exp.save(OUT/m/'common_changes_vs_reference.json',changes[m])
    result={'source_files':sources,'reference_model_unchanged':True,'common':comparison,
        'oof':{'every_row_fold_and_label_checked':n,'sampled_numeric_and_CSR_parity':sampled,
            'donor_fold_counts_recomputed':by_fold.tolist(),'given_groups_never_cross_folds':True,
            'held_out_profile_exclusion_self_check':'pass','source_and_given_union_self_check':'pass'},
        'selection_precedes_new_test':True,'diagnostics':stats,'given_totals':given_totals,'examples':examples}
    exp.save(OUT/'verification.json',result)
    print('FINAL VERIFICATION PASS',n,comparison['rows'],sampled,flush=True)


if __name__=='__main__':main()
