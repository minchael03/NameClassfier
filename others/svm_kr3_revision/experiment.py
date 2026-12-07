"""2026-12-04 unchanged revised splits: baseline, full roles, last-role ablation."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse
from collections import Counter
import ctypes
from ctypes import wintypes
import gc
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import threading
import time
import warnings

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
import sklearn
from scipy.sparse import csr_matrix,hstack
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from others.svm_kr3 import train_evaluate as base
from others.svm_kr3_roles.features import RoleVectorizer,surname_key,self_check

OUT=ROOT/'outputs/svm_kr3_revision_20261204'
DATA=ROOT/'data/names-v004-kr3'
COMMON=DATA/'testsets/kr3-common-v1/test.jsonl'
MODES=['baseline','roles','roles_last']
STAGE='startup'


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


class MemoryStatus(ctypes.Structure):
    _fields_=[('length',wintypes.DWORD),('load',wintypes.DWORD)]+[(k,ctypes.c_ulonglong) for k in
        ['total_phys','avail_phys','total_page','avail_page','total_virtual','avail_virtual','avail_extended']]


class ProcessMemory(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD)]+[(k,ctypes.c_size_t) for k in
        ['peak_rss','rss','peak_paged_pool','paged_pool','peak_nonpaged_pool','nonpaged_pool','pagefile','peak_pagefile','private']]


def memory_snapshot():
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    mem=MemoryStatus();mem.length=ctypes.sizeof(mem)
    proc=ProcessMemory();proc.cb=ctypes.sizeof(proc)
    ok1=kernel.GlobalMemoryStatusEx(ctypes.byref(mem))
    query=ctypes.WinDLL('psapi').GetProcessMemoryInfo
    query.argtypes=[wintypes.HANDLE,ctypes.POINTER(ProcessMemory),wintypes.DWORD]
    ok2=query(kernel.GetCurrentProcess(),ctypes.byref(proc),proc.cb)
    if not ok1 or not ok2:raise ctypes.WinError(ctypes.get_last_error())
    return {'stage':STAGE,'unix_time':time.time(),'pid':os.getpid(),'rss_bytes':proc.rss,
        'peak_rss_bytes':proc.peak_rss,'private_bytes':proc.private,'physical_total_bytes':mem.total_phys,
        'physical_available_bytes':mem.avail_phys,'system_memory_load_percent':mem.load}


def monitor(folder,stop):
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'resources.jsonl').open('w',encoding='utf-8') as f:
        while True:
            sample=memory_snapshot();f.write(json.dumps(sample)+'\n');f.flush()
            print('RESOURCE',json.dumps(sample),flush=True)
            if stop.wait(30):break
        f.write(json.dumps(memory_snapshot())+'\n')


def prepare():
    global STAGE
    self_check();base.self_check()
    STAGE='train_fingerprint_and_candidates'
    common=list(base.batches(COMMON,size=30000))[0]
    held=[json.loads(s) for s in (COMMON.parent/'held_out_variants.jsonl').read_text(encoding='utf-8').splitlines()]
    names={base.normalize(r['text']) for r in common+held};groups={r['group_id'] for r in common+held}
    bank=set();digest=hashlib.sha256();counts=Counter();styles=Counter()
    with (DATA/'train.jsonl').open('rb') as f:
        for line in f:
            digest.update(line);r=json.loads(line);counts['rows']+=1
            counts['common_or_held_name_overlap']+=base.normalize(r['text']) in names
            counts['common_or_held_group_overlap']+=r['group_id'] in groups
            if 'aug_surname' in r:
                bank.add(surname_key(r['aug_surname']));counts['candidate_source_rows']+=1
                styles[r['aug_style']]+=1
                assert base.normalize(r['text']).split()[-1]==base.normalize(r['aug_surname'])
    manifest=read(DATA/'manifest.json')
    assert digest.hexdigest()==manifest['splits']['train']['sha256']
    assert counts['rows']==manifest['splits']['train']['rows']
    assert counts['common_or_held_name_overlap']==counts['common_or_held_group_overlap']==0
    save(OUT/'surname_candidates.json',{'surnames':sorted(bank),'count':len(bank),**dict(counts),
        'styles':dict(styles),'train_sha256':digest.hexdigest(),
        'source':'new train aug_surname only; shares augmentation-generator information'})
    base.OUT=OUT;base.CACHE=OUT/'baseline/cache'
    STAGE='train_global_df_idf';v=base.fit_features()
    full=RoleVectorizer(v,bank,'roles');light=RoleVectorizer(v,bank,'roles_last')
    vectors={'baseline':v,'roles':full,'roles_last':light}
    dimensions={'baseline':len(v.vocabulary_),'roles':3*len(v.vocabulary_)+32772,
        'roles_last':2*len(v.vocabulary_)+32772}
    STAGE='three_training_csr_caches';handles={};nnz=Counter();n=0;checks=[];started=time.perf_counter()
    for mode in MODES:
        folder=OUT/mode/'cache';folder.mkdir(parents=True,exist_ok=True)
        handles[mode]={k:(folder/f'{k}.bin').open('wb') for k in ['data','indices','indptr']}
        np.array([0],np.int32).tofile(handles[mode]['indptr'])
        joblib.dump(vectors[mode],OUT/mode/'vectorizer.joblib',compress=3)
    with (OUT/'labels.bin').open('wb') as labels:
        for rows in base.batches(DATA/'train.jsonl',size=10000):
            texts=[r['text'] for r in rows];parts=full.parts(texts)
            xs={'baseline':parts[0], 'roles':normalize(hstack(parts,format='csr'),copy=False),
                'roles_last':normalize(hstack([parts[0],parts[1],parts[3],parts[4]],format='csr'),copy=False)}
            np.array([r['pattern_class'] for r in rows],np.int8).tofile(labels)
            for mode,x in xs.items():
                if n in (0,10000,20000):
                    expected=vectors[mode].transform([base.normalize(t) for t in texts[:5]])
                    diff=x[:5]-expected
                    assert not diff.nnz or np.max(np.abs(diff.data))<1e-12
                    checks.append({'mode':mode,'first_train_line':n+1,'direct_vs_cache':'pass'})
                x.data.astype(np.float64,copy=False).tofile(handles[mode]['data'])
                x.indices.astype(np.int32).tofile(handles[mode]['indices'])
                assert nnz[mode]+x.nnz<np.iinfo(np.int32).max
                (x.indptr[1:].astype(np.int64)+nnz[mode]).astype(np.int32).tofile(handles[mode]['indptr'])
                nnz[mode]+=x.nnz
            n+=len(rows)
            if n%500000==0:print('CACHE',n,dict(nnz),round(time.perf_counter()-started,1),flush=True)
    assert n==counts['rows']
    for mode in MODES:
        for f in handles[mode].values():f.close()
        save(OUT/mode/'cache/matrix.json',{'rows':n,'features':dimensions[mode],'nnz':nnz[mode],
            'train_sha256':digest.hexdigest(),'shared_build_seconds':time.perf_counter()-started})
    save(OUT/'cache_verification.json',checks)


def load_cache(mode):
    folder=OUT/mode/'cache';m=read(folder/'matrix.json')
    x=csr_matrix((np.memmap(folder/'data.bin',dtype=np.float64,mode='r',shape=(m['nnz'],)),
        np.memmap(folder/'indices.bin',dtype=np.int32,mode='r',shape=(m['nnz'],)),
        np.memmap(folder/'indptr.bin',dtype=np.int32,mode='r',shape=(m['rows']+1,))),
        shape=(m['rows'],m['features']),copy=False)
    y=np.memmap(OUT/'labels.bin',dtype=np.int8,mode='r',shape=(m['rows'],))
    return x,y,m


def fit(mode):
    global STAGE
    x,y,meta=load_cache(mode);v=joblib.load(OUT/mode/'vectorizer.joblib')
    assert meta['train_sha256']==read(DATA/'manifest.json')['splits']['train']['sha256']
    model=LinearSVC(C=1,class_weight='balanced',dual=False,tol=1e-4,max_iter=10000,random_state=42,verbose=1)
    STAGE='native_linear_svc_fit';started=time.perf_counter();print('FIT START',mode,x.shape,x.nnz,flush=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning);model.fit(x,y)
    assert not any(issubclass(w.category,ConvergenceWarning) for w in caught),'SVM failed to converge'
    seconds=time.perf_counter()-started
    # Release disk-backed training inputs before validation; each fit runs in its own process.
    del x,y;gc.collect();STAGE='validation';ys=[];pred=[]
    for rows in base.batches(DATA/'validation.jsonl'):
        ys.extend(r['pattern_class'] for r in rows)
        pred.extend(model.predict(v.transform([base.normalize(r['text']) for r in rows])).tolist())
    result={'mode':mode,'C':1,'class_weight':'balanced','fit_seconds':seconds,
        'iterations':int(model.n_iter_),'convergence_warning':False,**meta,**base.metric(np.array(ys),np.array(pred))}
    save(OUT/mode/'validation.json',result)
    joblib.dump({'vectorizer':v,'classifier':model,'config':result,'classes':[0,1,2]},OUT/mode/'model.joblib',compress=3)
    print('FIT COMPLETE',mode,result['macro_f1'],seconds,flush=True)


def common_evaluate(bundle,folder):
    digest=hashlib.sha256(COMMON.read_bytes()).hexdigest()
    assert digest==read(COMMON.parent/'manifest.json')['sha256']
    assert digest==read(OUT/'protocol.json')['dataset_manifest']['benchmarks'][0]['sha256']
    folder.mkdir(parents=True,exist_ok=True);ys=[];preds=[];real=[];strata=[];errors=[];sample=[]
    v,model=bundle['vectorizer'],bundle['classifier'];started=time.perf_counter()
    with (folder/'common_predictions.jsonl').open('w',encoding='utf-8') as f:
        offset=0
        for rows in base.batches(COMMON,size=5000):
            margins=model.decision_function(v.transform([base.normalize(r['text']) for r in rows]))
            predictions=model.classes_[margins.argmax(axis=1)]
            for j,(r,pp,mm) in enumerate(zip(rows,predictions,margins)):
                record={'test_line':offset+j+1,**r,'predicted_class':int(pp),'svm_margins':mm.tolist(),
                    'margin_gap':float(np.sort(mm)[-1]-np.sort(mm)[-2])}
                f.write(json.dumps(record,ensure_ascii=False)+'\n')
                if pp!=r['pattern_class']:errors.append(record)
                ys.append(r['pattern_class']);preds.append(int(pp));real.append(not r['is_synthetic']);strata.append(r['stratum'])
                if len(sample)<10000:sample.append(r['text'])
            offset+=len(rows)
    y=np.array(ys);pred=np.array(preds);real=np.array(real);strata=np.array(strata)
    result={'sha256':digest,'all':base.metric(y,pred),'real':base.metric(y[real],pred[real]),
        'synthetic':base.metric(y[~real],pred[~real]),'by_stratum':{},'error_count':len(errors),
        'prediction_write_seconds':time.perf_counter()-started}
    for name in sorted(set(strata)):
        mask=strata==name;result['by_stratum'][str(name)]=base.metric(y[mask],pred[mask])
    result['binary_projections']={k:base.binary_metrics((y==1 if k=='strict_class1' else y!=0).astype(int),
        (pred==1 if k=='strict_class1' else pred!=0).astype(float),0.5,probability=False)
        for k in ['strict_class1','include_mixed']}
    model.predict(v.transform([base.normalize(t) for t in sample[:500]]))
    times=[]
    for _ in range(3):
        t=time.perf_counter();model.predict(v.transform([base.normalize(t) for t in sample]));times.append(time.perf_counter()-t)
    result['inference_benchmark']={'rows':len(sample),'repeats':3,'seconds':times,'median_seconds':statistics.median(times),
        'includes':'normalization + transform + predict, no file I/O, warmed process'}
    errors.sort(key=lambda r:r['margin_gap'],reverse=True)
    save(folder/'common_errors.json',errors);save(folder/'common_metrics.json',result)
    # Independently recount saved predictions and reload the serialized model for parity.
    cm=np.zeros((3,3),dtype=int);records=[]
    with (folder/'common_predictions.jsonl').open(encoding='utf-8') as f:
        for i,line in enumerate(f):
            r=json.loads(line);cm[r['pattern_class'],r['predicted_class']]+=1
            if i%1000==0:records.append(r)
    assert cm.tolist()==result['all']['confusion_matrix']
    assert len(errors)==sum(cm.sum(axis=1)-np.diag(cm))
    reloaded=joblib.load(folder/'model.joblib') if (folder/'model.joblib').exists() else bundle
    assert np.array_equal(reloaded['classifier'].predict(reloaded['vectorizer'].transform(
        [base.normalize(r['text']) for r in records])),[r['predicted_class'] for r in records])
    save(folder/'common_verification.json',{'saved_confusion_matrix':'pass','saved_error_count':len(errors),
        'prediction_parity':'pass','rows':len(y)})
    print('COMMON COMPLETE',folder.name,result['all']['macro_f1'],flush=True)
    return result


def evaluate(mode):
    global STAGE
    folder=OUT/mode;bundle=joblib.load(folder/'model.joblib');base.OUT=folder
    STAGE='internal_test';result=base.evaluate(bundle)
    result.pop('dataset_audit',None) # The imported evaluator's old audit describes the pre-revision dataset.
    result['validation']=read(folder/'validation.json');save(folder/'metrics.json',result)
    base.verify(result);print('INTERNAL TEST COMPLETE',mode,result['test']['macro_f1'],flush=True)
    STAGE='common_test';result['common']=common_evaluate(bundle,folder)
    STAGE='binary_reference_tests';base.external_tests(bundle,result);save(folder/'metrics.json',result)


def old_evaluate():
    global STAGE
    for name,path in [('old_baseline',ROOT/'outputs/svm_kr3/model.joblib'),
                      ('old_roles',ROOT/'outputs/svm_kr3_roles/roles/model.joblib')]:
        STAGE=name;common_evaluate(joblib.load(path),OUT/name);gc.collect()


def run_child(phase,mode=None):
    command=[sys.executable,'-u',str(Path(__file__).resolve()),'--phase',phase]
    if mode:command+=['--model',mode]
    path=OUT/'logs'/f'{phase}_{mode or "shared"}.log';path.parent.mkdir(exist_ok=True)
    with path.open('w',encoding='utf-8') as log:
        process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
        code=process.wait()
    if code:raise RuntimeError(f'{phase} {mode} exited {code}; see {path}')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--phase',choices=['prepare','fit','evaluate','old'])
    parser.add_argument('--model',choices=MODES);args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.phase:
        memory_snapshot() # Fail visibly before work if self-process memory monitoring is unavailable.
        stop=threading.Event();folder=OUT/(args.model or args.phase)/args.phase
        thread=threading.Thread(target=monitor,args=(folder,stop),daemon=True);thread.start()
        try:
            if args.phase=='prepare':prepare()
            elif args.phase=='fit':fit(args.model)
            elif args.phase=='evaluate':evaluate(args.model)
            else:old_evaluate()
        finally:stop.set();thread.join()
        return
    started=time.perf_counter();manifest=read(DATA/'manifest.json')
    protocol={'date':'2026-12-04','dataset_manifest':manifest,'models':MODES,
        'parameters':{'C':1,'class_weight':'balanced','dual':False,'tol':1e-4,'max_iter':10000,'seed':42},
        'selection':'validation macro-F1; exact ties prefer fewer features; freeze before new test evaluation',
        'new_train_only':['vocabulary','IDF','surname_candidates'],'pcss_training':False,
        'dataset_modified_by_this_run':False,'old_models':'evaluate only, never retrain',
        'roles_last':'remove only first-candidate given-name TF-IDF; retain all candidate flags and position features',
        'normalization':'L2 per block and final concatenation; removing a block changes final scaling',
        'test_history':'common rows came from previously inspected test; internal/common share synthetic given-name groups',
        'environment':{'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__}}
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')['dataset_manifest']==manifest
    save(OUT/'protocol.json',protocol)
    if not (OUT/'old_roles/common_verification.json').exists():run_child('old')
    if not (OUT/'cache_verification.json').exists():run_child('prepare')
    for mode in MODES:
        if not (OUT/mode/'model.joblib').exists():run_child('fit',mode)
    validations={m:read(OUT/m/'validation.json') for m in MODES}
    winner=max(MODES,key=lambda m:(validations[m]['macro_f1'],-validations[m]['features']))
    frozen={'selected_variant':winner,'validation':validations,'train_sha256':manifest['splits']['train']['sha256'],
        'test_used_for_selection_this_run':False,'pcss_used_for_selection':False}
    if not (OUT/'selection_frozen.json').exists():save(OUT/'selection_frozen.json',frozen)
    else:assert read(OUT/'selection_frozen.json')==frozen
    print('SELECTION FROZEN',winner,flush=True)
    for mode in MODES:
        if not (OUT/mode/'metrics.json').exists() or 'pcss_binary_reference' not in read(OUT/mode/'metrics.json'):
            run_child('evaluate',mode)
    save(OUT/'comparison.json',{'protocol':protocol,'selection':frozen,
        'old_models':{m:read(OUT/m/'common_metrics.json') for m in ['old_baseline','old_roles']},
        'models':{m:read(OUT/m/'metrics.json') for m in MODES},'total_seconds':time.perf_counter()-started})
    print('ALL COMPLETE',winner,round(time.perf_counter()-started,1),flush=True)


if __name__=='__main__':main()
