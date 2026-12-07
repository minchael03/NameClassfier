"""Verify frozen inputs, all feature caches, validation selection and common outputs."""
from collections import Counter
import copy
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
from scipy.sparse import hstack
from others.svm_kc_position import experiment as exp
from others.svm_first_kc_gate.verify_results import vectorizer_state_hash
from others.svm_kr3_roles.features import normalized


def equal_csr(a,b):
    assert a.shape==b.shape
    assert np.array_equal(a.indptr,b.indptr) and np.array_equal(a.indices,b.indices)
    assert np.array_equal(a.data,b.data)


def close_csr(a,b):
    assert a.shape==b.shape
    difference=a-b
    assert not difference.nnz or np.max(np.abs(difference.data))<1e-12


def main():
    exp.self_check();out=exp.OUT
    protocol=exp.read(out/'protocol.json');manifest=protocol['dataset_manifest']
    for split,info in manifest['splits'].items():
        assert exp.sha(exp.DATA/f'{split}.jsonl')==info['sha256']
    assert exp.sha(exp.COMMON)==manifest['benchmarks'][0]['sha256']
    for item in exp.read(out/'provenance.json').values():assert exp.sha(Path(item['path']))==item['sha256']
    ref=joblib.load(exp.REFERENCE/'model.joblib');rv=ref['vectorizer']
    position=joblib.load(out/'position_vectorizer.joblib')
    prep=exp.read(out/'prepare_complete.json')
    assert exp.sha(out/'position_vectorizer.joblib')==prep['position_sha256']
    assert len(set(position.vocabulary_.values()))==len(position.vocabulary_)
    assert position.vocabulary_['first_suffix4=ilar']!=position.vocabulary_['last_suffix4=gong']
    models={'reference':ref}
    for mode in exp.MODES:
        bundle=joblib.load(out/mode/'model.joblib');v=bundle['vectorizer'];model=bundle['classifier']
        assert model.get_params()==ref['classifier'].get_params()
        assert model.classes_.tolist()==[0,1,2]
        assert exp.sha(out/mode/'model.joblib')==exp.read(out/mode/'fit_complete.json')['model_sha256']
        assert vectorizer_state_hash(rv)==vectorizer_state_hash(v.base)
        assert v.mode==mode
        if mode!='no_kc':assert v.position.vocabulary_==position.vocabulary_
        for key in ['data','indices','indptr']:
            assert exp.sha(out/mode/'cache'/f'{key}.bin')==prep['cache_hashes'][mode][key]
        models[mode]=bundle
    canonical_hash=vectorizer_state_hash(rv)
    # Independent position implementation: reuse the original RoleVectorizer._position
    # with its hasher replaced by the train dictionary, instead of new position_dict().
    independent_role=copy.copy(rv.base_vectorizer)
    independent_role.hasher=position
    independent_style=copy.copy(rv);independent_style.base_vectorizer=independent_role
    source,labels,meta=exp.old.load_cache('both')
    caches={mode:exp.load_cache(mode)[0] for mode in exp.MODES}
    k=len(rv.base_vectorizer.base_vectorizer.vocabulary_);d=len(position.vocabulary_)
    profiles=joblib.load(exp.SOURCE/'oof_profiles.joblib')
    folds=exp.old.FoldMap(exp.read(exp.SOURCE/'fold_components.json'))
    train_keys=set();offset=direct_checks=0;counts=Counter()
    for rows in exp.old.base.batches(exp.DATA/'train.jsonl',size=10000):
        n=len(rows);texts=[r['text'] for r in rows];old=source[offset:offset+n]
        assert np.array_equal(labels[offset:offset+n],[r['pattern_class'] for r in rows])
        counts.update(r['pattern_class'] for r in rows)
        # Independently reconstruct input keys with the old implementation's local hasher.
        class Capture:
            def transform(self,items):
                items=list(items)
                for item in items:train_keys.update(item)
                return position.transform(items)
        independent_role.hasher=Capture()
        pos=independent_role._position([normalized(t).split() for t in texts])
        gain=np.sqrt(np.asarray(old[:,k:k+32768].power(2).sum(axis=1)).ravel())
        expected_pos=pos.multiply(gain[:,None]).tocsr()
        for mode,x in caches.items():
            z=x[offset:offset+n]
            if mode=='no_kc':equal_csr(z,hstack([old[:,:-6],old[:,-4:]],format='csr'))
            else:
                equal_csr(z[:,:k],old[:,:k])
                expected_tail=old[:,k+32768:] if mode=='exact_position' else hstack([old[:,k+32768:-6],old[:,-4:]],format='csr')
                equal_csr(z[:,k+d:],expected_tail)
                close_csr(z[:,k:k+d],expected_pos)
                assert np.allclose(z[:,k:k+d].power(2).sum(axis=1),old[:,k:k+32768].power(2).sum(axis=1),atol=1e-14)
            assert z.shape[1]==models[mode]['classifier'].n_features_in_
            if offset%100000==0:
                independent_role.hasher=position
                for j in [0,n-1]:
                    p=profiles[folds.fold(rows[j]['group_id'])]
                    direct=(rv if mode=='no_kc' else independent_style).transform([texts[j]],profile=p)
                    if mode!='exact_position':direct=hstack([direct[:,:-6],direct[:,-4:]],format='csr')
                    close_csr(z[j],direct);direct_checks+=1
        offset+=n
        if offset%500000==0:print('ALL CACHE COLUMNS CHECKED',offset,flush=True)
    assert offset==meta['rows'] and train_keys==set(position.vocabulary_)
    assert [counts[c] for c in range(3)]==exp.read(out/'position_vocabulary_audit.json')['class_counts']
    del caches,source,labels,x,z,old,expected_tail,expected_pos,pos,gain
    vals={}
    for mode,bundle in models.items():
        truth=[];pred=[]
        for rows in exp.old.base.batches(exp.DATA/'validation.jsonl',size=10000):
            truth.extend(r['pattern_class'] for r in rows)
            pred.extend(bundle['classifier'].predict(bundle['vectorizer'].transform([r['text'] for r in rows])).tolist())
        measured=exp.old.base.metric(np.array(truth),np.array(pred));saved=exp.read(out/mode/'validation.json')
        assert measured['confusion_matrix']==saved['confusion_matrix'] and measured['macro_f1']==saved['macro_f1']
        vals[mode]=measured
        print('VALIDATION RECHECK',mode,measured['macro_f1'],flush=True)
    selection=exp.read(out/'selection_frozen.json')
    selected=max(vals,key=lambda m:vals[m]['macro_f1'])
    assert selected==selection['selected_variant']
    assert not selection['test_used_for_selection_this_run']
    assert (out/'selection_frozen.json').stat().st_mtime_ns < min((out/m/'common_predictions.jsonl').stat().st_mtime_ns for m in exp.MODES)
    raw=exp.read_lines(exp.COMMON);all_predictions={};analyses={}
    for mode,bundle in models.items():
        saved=exp.read_lines(out/mode/'common_predictions.jsonl')
        assert len(saved)==len(raw)==30000
        fresh=[]
        vocabulary_before=joblib.hash(bundle['vectorizer'].position.vocabulary_) if mode in ['exact_position','both'] else None
        for start in range(0,len(raw),5000):
            scores=bundle['classifier'].decision_function(bundle['vectorizer'].transform([r['text'] for r in raw[start:start+5000]]))
            for j,score in enumerate(scores,start):
                row=saved[j]
                assert row['test_line']==j+1
                for key,value in raw[j].items():assert row[key]==value
                assert np.allclose(score,row['svm_margins'],atol=1e-11,rtol=0)
                assert int(np.argmax(score))==row['predicted_class']
                assert np.isclose(np.sort(score)[-1]-np.sort(score)[-2],row['margin_gap'],atol=1e-11)
                fresh.append(int(np.argmax(score)))
        if vocabulary_before:assert joblib.hash(bundle['vectorizer'].position.vocabulary_)==vocabulary_before
        y=np.array([r['pattern_class'] for r in raw]);pred=np.array(fresh)
        measured=exp.old.base.metric(y,pred);metrics=exp.read(out/mode/'common_metrics.json')
        assert measured['confusion_matrix']==metrics['all']['confusion_matrix'] and measured['macro_f1']==metrics['all']['macro_f1']
        expected_errors=sorted([r for r in saved if r['pattern_class']!=r['predicted_class']],key=lambda r:r['margin_gap'],reverse=True)
        assert expected_errors==exp.read(out/mode/'common_errors.json')
        assert len(expected_errors)==metrics['error_count']
        all_predictions[mode]=saved
        cohort={g:Counter(r['predicted_class'] for r in saved if r.get('aug_given')==g and r['pattern_class']==2) for g in ['autumn','pilar','keri','reina']}
        analyses[mode]={'errors':len(expected_errors),'directions':{f'{i}->{j}':measured['confusion_matrix'][i][j] for i in range(3) for j in range(3) if i!=j},
            'four_given_predictions':{g:{str(c):v[c] for c in range(3)} for g,v in cohort.items()},
            'four_given_2to1':sum(v[1] for v in cohort.values()),
            'real_errors':sum(not r['is_synthetic'] for r in expected_errors),
            'CN_HK_TW_MO_errors':sum(r.get('country') in {'CN','HK','TW','MO'} for r in expected_errors)}
        if mode!='reference':
            refrows=all_predictions['reference'];changes=exp.read(out/mode/'common_changes_vs_reference.json')
            expected={'corrected':[],'regressed':[],'both_wrong_changed':[]}
            for a,b in zip(refrows,saved,strict=True):
                aok=a['pattern_class']==a['predicted_class'];bok=b['pattern_class']==b['predicted_class']
                rec={**b,'reference_prediction':a['predicted_class'],'reference_svm_margins':a['svm_margins']}
                if not aok and bok:expected['corrected'].append(rec)
                if aok and not bok:expected['regressed'].append(rec)
                if not aok and not bok and a['predicted_class']!=b['predicted_class']:expected['both_wrong_changed'].append(rec)
            assert changes==expected
            analyses[mode]['changes']={key:len(v) for key,v in expected.items()}
            analyses[mode]['old_2to1_corrected']=sum(r['pattern_class']==2 and r['reference_prediction']==1 for r in expected['corrected'])
            analyses[mode]['new_2to1_regressed']=sum(r['pattern_class']==2 and r['predicted_class']==1 for r in expected['regressed'])
        print('COMMON RECHECK',mode,len(expected_errors),flush=True)
    exp.save(out/'error_analysis.json',analyses)
    exp.save(out/'verification.json',{'status':'PASS','original_hashes':'all match','train_dictionary_exact_observed_key_set':True,
        'position_vocabulary_size':len(train_keys),'position_keys_unique':True,'unknown_test_keys_do_not_mutate_vocabulary':True,
        'source_vectorizer_canonical_hash':canonical_hash,'same_SVM_hyperparameters':True,
        'all_cache_rows_checked':offset,'all_original_stored_values_compared':meta['nnz'],'OOF_independent_direct_checks':direct_checks,
        'position_reconstruction':'original RoleVectorizer._position with exact dictionary; every train row',
        'unchanged_other_blocks':'bitwise equal; removed K-C physically absent; position norms retained',
        'validation_rows_repredicted_per_model':len(truth),'validation_models':list(models),'selection':selected,
        'selection_before_new_common':True,'common_rows_repredicted_per_model':len(raw),'saved_errors_and_changes_exact':True})
    print('FINAL VERIFICATION PASS',selected,flush=True)


if __name__=='__main__':main()
