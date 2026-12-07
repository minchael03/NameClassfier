"""Controlled feature ablation on unchanged names-v004-kr3 splits."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import warnings

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
from scipy.sparse import csr_matrix,hstack
from sklearn.preprocessing import normalize as l2_normalize
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from others.svm_kr3 import train_evaluate as base
from others.svm_kr3_roles.features import RoleVectorizer,surname_key,self_check

OUT=ROOT/'outputs/svm_kr3_roles'
BASE_OUT=ROOT/'outputs/svm_kr3'
DATA=ROOT/'data/names-v004-kr3'
MODES=['position','roles']


def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def surname_candidates():
    bank=set();n=0;digest=hashlib.sha256()
    with (DATA/'train.jsonl').open('rb') as stream:
        for line in stream:
            digest.update(line)
            if b'"aug_surname"' in line:
                r=json.loads(line);bank.add(surname_key(r['aug_surname']));n+=1
    expected=json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))['splits']['train']['sha256']
    assert digest.hexdigest()==expected
    bank.discard('')
    save(OUT/'surname_candidates.json',{'surnames':sorted(bank),'count':len(bank),
        'source':'train.jsonl aug_surname only','source_rows':n,'train_sha256':expected,
        'caveat':'Training augmentation metadata shares generator knowledge; not an independently verified surname lexicon',
        'used_for':'candidate flags and role-gated character features, never class labels'})
    return bank


def write_caches(v,bank,baseline_meta):
    started=time.perf_counter()
    raw,y=base.load_matrix(baseline_meta)
    features={mode:RoleVectorizer(v,bank,mode) for mode in MODES}
    handles={};nnz=Counter();n=0;checks=[]
    for mode in MODES:
        folder=OUT/mode/'cache';folder.mkdir(parents=True,exist_ok=True)
        handles[mode]={name:(folder/f'{name}.bin').open('wb') for name in ['data','indices','indptr']}
        np.array([0],dtype=np.int32).tofile(handles[mode]['indptr'])
    for rows in base.batches(DATA/'train.jsonl',size=10000):
        names=[r['text'] for r in rows]
        parts=features['roles'].parts(names,base=raw[n:n+len(rows)])
        matrices={'position':l2_normalize(hstack(parts[:2],format='csr'),copy=False),
                  'roles':l2_normalize(hstack(parts,format='csr'),copy=False)}
        for mode,x in matrices.items():
            if n in (0,10000,20000):
                expected=features[mode].transform(names[:3])
                assert np.allclose((x[:3]-expected).data,0,atol=1e-12)
                checks.append({'mode':mode,'train_first_row':n+1,'cached_direct_features':'pass'})
            x.data.tofile(handles[mode]['data']);x.indices.astype(np.int32).tofile(handles[mode]['indices'])
            (x.indptr[1:].astype(np.int64)+nnz[mode]).astype(np.int32).tofile(handles[mode]['indptr'])
            nnz[mode]+=x.nnz
            assert nnz[mode]<np.iinfo(np.int32).max
        assert np.array_equal(y[n:n+len(rows)],[r['pattern_class'] for r in rows])
        n+=len(rows)
        if n%500000==0:print('FEATURE CACHE',n,dict(nnz),'seconds',round(time.perf_counter()-started,1),flush=True)
    assert n==baseline_meta['rows']
    for mode in MODES:
        for file in handles[mode].values():file.close()
        k=len(v.vocabulary_)+32768+(2*len(v.vocabulary_)+4 if mode=='roles' else 0)
        save(OUT/mode/'cache/matrix.json',{'rows':n,'features':k,'nnz':nnz[mode],
            'train_sha256':baseline_meta['sha256'],'build_seconds_shared':time.perf_counter()-started})
        joblib.dump(features[mode],OUT/mode/'vectorizer.joblib',compress=3)
    save(OUT/'cache_verification.json',checks)


def load_cache(mode):
    folder=OUT/mode/'cache';meta=json.loads((folder/'matrix.json').read_text(encoding='utf-8'))
    x=csr_matrix((np.memmap(folder/'data.bin',dtype=np.float64,mode='r',shape=(meta['nnz'],)),
                  np.memmap(folder/'indices.bin',dtype=np.int32,mode='r',shape=(meta['nnz'],)),
                  np.memmap(folder/'indptr.bin',dtype=np.int32,mode='r',shape=(meta['rows']+1,))),
                 shape=(meta['rows'],meta['features']),copy=False)
    y=np.memmap(BASE_OUT/'cache/labels.bin',dtype=np.int8,mode='r',shape=(meta['rows'],))
    return x,y,meta


def fit(mode):
    v=joblib.load(OUT/mode/'vectorizer.joblib')
    x,y,meta=load_cache(mode)
    model=LinearSVC(C=1,class_weight='balanced',dual=False,tol=1e-4,max_iter=10000,random_state=42)
    print('FIT START',mode,x.shape,x.nnz,flush=True);started=time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning);model.fit(x,y)
    warning=any(issubclass(w.category,ConvergenceWarning) for w in caught)
    if warning:raise RuntimeError(f'{mode}: convergence warning')
    seconds=time.perf_counter()-started
    ys=[];preds=[]
    for rows in base.batches(DATA/'validation.jsonl'):
        ys.extend(r['pattern_class'] for r in rows)
        preds.extend(model.predict(v.transform([r['text'] for r in rows])).tolist())
    result={'mode':mode,'C':1,'class_weight':'balanced','iterations':int(model.n_iter_),
        'fit_seconds':seconds,'features':meta['features'],'nnz':meta['nnz'],
        'convergence_warning':False,**base.metric(np.array(ys),np.array(preds))}
    indices=np.flatnonzero(y==2);train_pred=model.predict(x[indices])
    result['train_class2_recall']=float(np.mean(train_pred==2))
    save(OUT/mode/'validation.json',result)
    joblib.dump({'vectorizer':v,'classifier':model,'config':result,'classes':[0,1,2],
                 'prediction':'raw-margin argmax'},OUT/mode/'model.joblib',compress=3)
    print('FIT COMPLETE',json.dumps({k:result[k] for k in ['mode','fit_seconds','iterations','macro_f1','accuracy','train_class2_recall']}),flush=True)
    del x,y,model;gc.collect()
    return result


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse-caches',action='store_true')
    parser.add_argument('--evaluate-only',action='store_true')
    args=parser.parse_args();self_check();OUT.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    baseline=json.loads((BASE_OUT/'metrics.json').read_text(encoding='utf-8'))
    manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    assert baseline['selection']['selected']['C']==1 and baseline['selection']['selected']['class_weight']=='balanced'
    assert baseline['selection']['train_sha256']==manifest['splits']['train']['sha256']
    protocol={'baseline':'outputs/svm_kr3/model.joblib','parameters':{'C':1,'class_weight':'balanced','seed':42},
        'variants':MODES,'selection':'validation macro-F1 across baseline/position/roles; no test tuning',
        'position':'FeatureHasher 32768 unsigned bins; first/last prefix/suffix 2-4, token count, initials fraction',
        'roles':'train-derived surname candidate flags + separate first/last candidate given-name char TF-IDF 2-4',
        'idf':'original train-only TF-IDF vocabulary and IDF reused; each block and concatenated vector L2-normalized',
        'no_label_changes':True,'no_rows_removed':True,'no_resplit':True}
    save(OUT/'protocol.json',protocol)
    if not args.reuse_caches and not args.evaluate_only:
        bank=surname_candidates();v=joblib.load(BASE_OUT/'vectorizer.joblib')
        meta=json.loads((BASE_OUT/'cache/matrix.json').read_text(encoding='utf-8'))
        write_caches(v,bank,meta)
    if args.evaluate_only:
        trials=[json.loads((OUT/m/'validation.json').read_text(encoding='utf-8')) for m in MODES]
    else:trials=[fit(mode) for mode in MODES]
    all_val={'baseline':baseline['selection']['selected'],**{r['mode']:r for r in trials}}
    winner=max(all_val,key=lambda k:all_val[k]['macro_f1'])
    frozen={'selected_variant':winner,'validation':all_val,'parameters_fixed':True,
            'test_used_for_selection':False,'pcss_used_for_selection':False}
    if not args.evaluate_only:save(OUT/'selection_frozen.json',frozen)
    else:assert winner==json.loads((OUT/'selection_frozen.json').read_text(encoding='utf-8'))['selected_variant']
    print('SELECTION FROZEN',winner,flush=True)
    summary={'protocol':protocol,'selection':frozen,'baseline':baseline,'variants':{}}
    for mode in MODES:
        base.OUT=OUT/mode
        bundle=joblib.load(OUT/mode/'model.joblib')
        result=base.evaluate(bundle)
        result['validation']=all_val[mode]
        save(OUT/mode/'metrics.json',result)
        print('TEST COMPLETE',mode,result['test']['macro_f1'],result['test']['classification_report']['mixed'],flush=True)
        base.external_tests(bundle,result)
        save(OUT/mode/'metrics.json',result)
        base.verify(result)
        summary['variants'][mode]=result
        save(OUT/'comparison.json',summary)
        del bundle;gc.collect()
    summary['total_seconds']=time.perf_counter()-started
    save(OUT/'comparison.json',summary)
    print('ALL COMPLETE',winner,summary['total_seconds'],flush=True)


if __name__=='__main__':main()
