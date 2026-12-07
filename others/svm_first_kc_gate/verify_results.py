"""Recount the train gate and compare every cached value plus saved predictions."""
from collections import Counter
from itertools import zip_longest
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
from others.svm_first_kc_gate import experiment as exp
from others.svm_kr3_roles.features import normalized,surname_key


def direct_gate(rows,bank):
    flags=[]
    for r in rows:
        tokens=normalized(r['text']).split()
        flags.append(len(tokens)>1 and surname_key(tokens[0]) in bank)
    return np.array(flags,dtype=bool)


def check_features(a,b,active,column):
    assert a.shape==b.shape
    assert np.array_equal(a.indices,b.indices) and np.array_equal(a.indptr,b.indptr)
    expected=a.data.copy()
    for row in np.flatnonzero(~active):
        lo,hi=a.indptr[row:row+2]
        where=np.flatnonzero(a.indices[lo:hi]==column)+lo
        expected[where]=0.
    assert np.array_equal(expected,b.data)


def vectorizer_state_hash(v):
    # Pickled frozenset iteration order is not a cross-process identity check.
    # Canonicalize only those unordered fields; hash every other stored attribute.
    role=dict(vars(v.base_vectorizer))
    role['surnames']=tuple(sorted(role['surnames']))
    state=dict(vars(v));state['surnames']=tuple(sorted(state['surnames']))
    state['base_vectorizer']=(type(v.base_vectorizer).__module__,type(v.base_vectorizer).__name__,role)
    return joblib.hash((type(v).__module__,type(v).__name__,state))


def main():
    exp.self_check()
    out,old=exp.OUT,exp.old
    d=exp.read(out/'comparison.json');frozen=exp.read(out/'selection_frozen.json')
    manifest=d['protocol']['dataset_manifest']
    for split,info in manifest['splits'].items():
        assert exp.sha(exp.DATA/f'{split}.jsonl')==info['sha256']
    assert exp.sha(exp.COMMON)==manifest['benchmarks'][0]['sha256']
    for item in exp.read(out/'provenance.json').values():assert exp.sha(Path(item['path']))==item['sha256']
    reference=joblib.load(exp.REFERENCE/'model.joblib');gated=joblib.load(out/'gated/model.joblib')
    assert exp.sha(out/'gated/model.joblib')==exp.read(out/'gated/fit_complete.json')['model_sha256']
    rv,gv=reference['vectorizer'],gated['vectorizer']
    rm,gm=reference['classifier'],gated['classifier']
    assert gm.get_params()==rm.get_params()
    assert vectorizer_state_hash(rv)==vectorizer_state_hash(gv.base)
    assert rv.base_vectorizer.base_vectorizer.vocabulary_==gv.base.base_vectorizer.base_vectorizer.vocabulary_
    assert np.array_equal(rv.base_vectorizer.base_vectorizer.idf_,gv.base.base_vectorizer.base_vectorizer.idf_)
    assert np.array_equal(rv.profiles.log_probs,gv.base.profiles.log_probs)
    assert np.array_equal(rv.scale,gv.base.scale)
    assert np.array_equal(rv.base_vectorizer.role_keep,gv.base.base_vectorizer.role_keep)
    exp.save(out/'vectorizer_state_verification.json',{
        'canonical_state_hash':vectorizer_state_hash(rv),'unordered_surname_sets_equal':rv.surnames==gv.base.surnames,
        'vocabulary_IDF_profiles_scale_role_mask':'identical',
        'method':'sort the two frozenset surname fields; compare hash of all other stored vectorizer/role state',
        'original_prepare_object_hash':exp.read(out/'gate_audit.json')['base_vectorizer_hash'],
        'raw_object_hash_note':'opaque within-process diagnostic; frozenset pickle order is not canonical'})
    assert rv.surnames==gv.surnames and gm.n_features_in_==rm.n_features_in_
    assert np.array_equal(gm.classes_,rm.classes_) and gm.classes_.tolist()==[0,1,2]
    raw,y,meta=old.load_cache('both');x,_,_=exp.load_cache();column=meta['features']-6
    assert meta['train_sha256']==manifest['splits']['train']['sha256']
    active=np.memmap(out/'first_candidate.bin',dtype=np.uint8,mode='r',shape=(meta['rows'],))
    profiles=joblib.load(exp.SOURCE/'oof_profiles.joblib')
    folds=old.FoldMap(exp.read(exp.SOURCE/'fold_components.json'))
    assignments=np.memmap(exp.SOURCE/'oof_folds.bin',dtype=np.int8,mode='r',shape=(meta['rows'],))
    counts=np.zeros(3,np.int64);ons=np.zeros(3,np.int64);bank=set();checks=offset=0
    for rows in old.base.batches(exp.DATA/'train.jsonl',size=10000):
        n=len(rows);flags=direct_gate(rows,rv.surnames)
        assert np.array_equal(flags,active[offset:offset+n].astype(bool))
        truth=np.array([r['pattern_class'] for r in rows])
        assert np.array_equal(truth,y[offset:offset+n])
        counts+=np.bincount(truth,minlength=3);ons+=np.bincount(truth[flags],minlength=3)
        bank.update(surname_key(r['aug_surname']) for r in rows if 'aug_surname' in r)
        if offset%100000==0:
            for j in [0,n-1]:
                r=rows[j];f=folds.fold(r['group_id']);assert f==assignments[offset+j]
                old_x=rv.transform([r['text']],profile=profiles[f])
                new_x=gv.transform([r['text']],profile=profiles[f])
                check_features(old_x,new_x,flags[j:j+1],column)
                for stored,direct in [(raw[offset+j],old_x),(x[offset+j],new_x)]:
                    delta=stored-direct
                    assert not delta.nnz or np.max(np.abs(delta.data))<1e-12
                checks+=1
        offset+=n
        if offset%1000000==0:print('TRAIN GATE VERIFICATION',offset,flush=True)
    assert offset==meta['rows'] and bank==rv.surnames
    audit=exp.read(out/'gate_audit.json')
    assert counts.tolist()==audit['class_counts'] and ons.tolist()==audit['first_candidate_on_by_class']
    # Independently reconstruct expected values for all 271M stored entries.
    zeroed=np.zeros(3,np.int64)
    for start in range(0,meta['nnz'],1000000):
        end=min(start+1000000,meta['nnz']);expected=raw.data[start:end].copy()
        positions=np.flatnonzero(raw.indices[start:end]==column)
        rows=np.searchsorted(raw.indptr,positions+start,side='right')-1
        blocked=~active[rows].astype(bool)
        nonzero=raw.data[start+positions[blocked]]!=0
        zeroed+=np.bincount(y[rows[blocked][nonzero]],minlength=3)
        expected[positions[blocked]]=0.
        assert np.array_equal(x.data[start:end],expected)
    assert zeroed.tolist()==audit['nonzero_values_zeroed_by_class']
    prep=exp.read(out/'prepare_complete.json')
    assert exp.sha(out/'gated_data.bin')==prep['gated_data_sha256']
    assert exp.sha(out/'first_candidate.bin')==prep['gate_sha256']
    del raw,x,y,active
    print('ALL CACHE VALUES VERIFIED',meta['rows'],meta['nnz'],checks,flush=True)

    # Saved models must reproduce both validation results before checking the selected rank.
    truth=[];pred={m:[] for m in ['reference','gated']}
    for rows in old.base.batches(exp.DATA/'validation.jsonl',size=10000):
        names=[r['text'] for r in rows];a=rv.transform(names);b=gv.transform(names)
        check_features(a,b,direct_gate(rows,rv.surnames),column)
        truth.extend(r['pattern_class'] for r in rows)
        pred['reference'].extend(rm.predict(a).tolist());pred['gated'].extend(gm.predict(b).tolist())
    for mode in pred:
        measured=old.base.metric(np.array(truth),np.array(pred[mode]))
        saved=exp.read(out/mode/'validation.json')
        assert measured['confusion_matrix']==saved['confusion_matrix']
        assert measured['macro_f1']==saved['macro_f1']
    selected=max(frozen['validation'],key=lambda m:frozen['validation'][m]['macro_f1'])
    assert selected==frozen['selected_variant'] and d['selection']==frozen
    assert not exp.read(out/'gated/validation.json')['convergence_warning']
    assert (out/'selection_frozen.json').stat().st_mtime<(out/'gated/common_predictions.jsonl').stat().st_mtime
    print('VALIDATION AND SELECTION VERIFIED',selected,flush=True)

    records={m:[json.loads(s) for s in (out/m/'common_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
             for m in ['reference','gated']}
    source=[r for batch in old.base.batches(exp.COMMON) for r in batch]
    cms={m:np.zeros((3,3),np.int64) for m in records};errors={m:[] for m in records}
    corrected=[];regressed=[];score_audit=[]
    first_status={k:{m:Counter() for m in records} for k in ['on','off']}
    given={m:Counter() for m in records};regions={m:0 for m in records}
    real_errors={m:0 for m in records};directions={m:Counter() for m in records}
    for start in range(0,len(source),5000):
        rows=source[start:start+5000];names=[r['text'] for r in rows]
        a=rv.transform(names);b=gv.transform(names);flags=direct_gate(rows,rv.surnames)
        check_features(a,b,flags,column)
        matrices={'reference':a,'gated':b};models={'reference':rm,'gated':gm}
        values={m:matrices[m][:,column].toarray().ravel() for m in matrices}
        scores={m:models[m].decision_function(matrices[m]) for m in matrices}
        for mode in records:
            saved=records[mode][start:start+len(rows)]
            assert np.allclose(scores[mode],[r['svm_margins'] for r in saved],rtol=1e-9,atol=1e-10)
            assert np.array_equal(models[mode].classes_[scores[mode].argmax(axis=1)],[r['predicted_class'] for r in saved])
        for j,r in enumerate(rows):
            entries={m:records[m][start+j] for m in records}
            for mode,p in entries.items():
                assert p['test_line']==start+j+1 and all(p[k]==v for k,v in r.items())
                yt,yp=r['pattern_class'],p['predicted_class'];cms[mode][yt,yp]+=1
                status=first_status['on' if flags[j] else 'off'][mode]
                status['rows']+=1;status['errors']+=yt!=yp
                if yt!=yp:
                    errors[mode].append(p);directions[mode][f'{yt}->{yp}']+=1
                    real_errors[mode]+=not r['is_synthetic'];regions[mode]+=r.get('country') in {'CN','HK','TW','MO'}
                if yt==2 and yp==1:given[mode][r.get('aug_given') or '(source)']+=1
            old_r,new_r=entries['reference'],entries['gated'];yt=r['pattern_class']
            changed={**new_r,'reference_prediction':old_r['predicted_class'],
                'reference_svm_margins':old_r['svm_margins'],'reference_margin_gap':old_r['margin_gap']}
            if old_r['predicted_class']!=yt and new_r['predicted_class']==yt:corrected.append(changed)
            if old_r['predicted_class']==yt and new_r['predicted_class']!=yt:regressed.append(changed)
            if yt==2 and (old_r['predicted_class']==1 or new_r['predicted_class']==1):
                score_audit.append({'test_line':start+j+1,'text':r['text'],'aug_given':r.get('aug_given'),
                    'first_candidate':bool(flags[j]),'reference_prediction':old_r['predicted_class'],
                    'gated_prediction':new_r['predicted_class'],
                    **{mode:{'first_KC_value':float(values[mode][j]),
                        'first_KC_gap_contribution':float(values[mode][j]*(models[mode].coef_[1,column]-models[mode].coef_[2,column])),
                        'gap_1_minus_2':float(scores[mode][j,1]-scores[mode][j,2])} for mode in records}})
    assert len(source)==30000 and all(len(v)==len(source) for v in records.values())
    for mode in records:
        saved=exp.read(out/mode/'common_metrics.json')
        assert cms[mode].tolist()==saved['all']['confusion_matrix']
        assert len(errors[mode])==saved['error_count']
        assert sorted(errors[mode],key=lambda r:r['margin_gap'],reverse=True)==exp.read(out/mode/'common_errors.json')
    paired={'corrected':corrected,'regressed':regressed}
    assert paired==exp.read(out/'gated/common_changes_vs_reference.json')
    exp.save(out/'score_audit.json',score_audit)
    summary={'directions':{m:dict(v) for m,v in directions.items()},'real_errors':real_errors,
        'region_errors':regions,'2_to_1_by_given':{m:dict(v) for m,v in given.items()},
        'first_candidate_subsets':{s:{m:dict(v) for m,v in models.items()} for s,models in first_status.items()},
        'corrected':len(corrected),'regressed':len(regressed),
        'reference_2to1_corrected':sum(r['pattern_class']==2 and r['reference_prediction']==1 for r in corrected),
        'new_2to1':sum(r['pattern_class']==2 and r['predicted_class']==1 for r in regressed)}
    exp.save(out/'error_analysis.json',summary)
    exp.save(out/'verification.json',{'source_and_baseline_hashes':'pass','model_parameters':'identical',
        'training_gate_all_rows':meta['rows'],'all_cached_values_checked':meta['nnz'],
        'OOF_direct_checks':checks,'all_other_cached_values':'bitwise unchanged',
        'validation_reprediction':'pass','common_all_row_features_and_prediction_parity':'pass',
        'common_original_fields_order_metrics_errors_changes':'pass','selection':'pass',
        'selected_variant':selected,'convergence_warning':False,'paired':summary})
    print('FINAL VERIFICATION PASS',selected,summary,flush=True)


if __name__=='__main__':main()
