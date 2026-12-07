"""Group-cross-fitted style features; three fixed Linear SVM ablations on common test."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import warnings

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
from scipy.sparse import csr_matrix,hstack
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from others.svm_kr3 import train_evaluate as base
from others.svm_kr3_revision import experiment as previous
from others.svm_style_profiles.features import (A,NAMES,INDICES,CharacterProfiles,StyleVectorizer,
    add_counts,donor,empty_counts,roman_word,scale_features,self_check)

OUT=ROOT/'outputs/svm_style_profiles_20261204'
REFERENCE=ROOT/'outputs/svm_kr3_revision_20261204'
DATA=ROOT/'data/names-v004-kr3'
COMMON=DATA/'testsets/kr3-common-v1/test.jsonl'
MODES=['kc','mixed','both']


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


class FoldMap:
    def __init__(self,parents=None):self.parents=parents or {}
    def root(self,key):
        if key not in self.parents:self.parents[key]=key
        while self.parents[key]!=key:
            self.parents[key]=self.parents[self.parents[key]];key=self.parents[key]
        return key
    def union(self,a,b):
        a,b=self.root(a),self.root(b)
        if a!=b:self.parents[max(a,b)]=min(a,b)
    def fold(self,group):
        key='group:'+group
        root=self.root(key) if key in self.parents else key
        return int.from_bytes(hashlib.sha256(('42|'+root).encode()).digest()[:8],'little')%3


def fold_self_check():
    folds=FoldMap();folds.union('group:a','given:daniel');folds.union('group:b','given:daniel')
    folds.union('group:b','given:danny');folds.union('group:c','given:danny')
    assert len({folds.fold(g) for g in ['a','b','c']})==1
    copied=FoldMap(dict(folds.parents))
    assert all(copied.fold(g)==folds.fold(g) for g in ['a','b','c','unseen'])
    print('FOLD CHECK PASS: source groups and given-name components stay together')


def prepare():
    self_check();fold_self_check();start=time.perf_counter()
    manifest=read(DATA/'manifest.json');assert manifest==read(REFERENCE/'protocol.json')['dataset_manifest']
    bank=set(read(REFERENCE/'surname_candidates.json')['surnames'])
    sizes=[Counter(),Counter(),Counter()];folds=FoldMap();audit=[];counts=Counter();digest=hashlib.sha256()
    common=[json.loads(s) for s in COMMON.read_text(encoding='utf-8').splitlines()]
    held=[json.loads(s) for s in (COMMON.parent/'held_out_variants.jsonl').read_text(encoding='utf-8').splitlines()]
    forbidden_names={base.normalize(r['text']) for r in common+held};forbidden_groups={r['group_id'] for r in common+held}
    with (DATA/'train.jsonl').open('rb') as f:
        for line in f:
            digest.update(line);r=json.loads(line);counts['rows']+=1;g=r['group_id']
            assert base.normalize(r['text']) not in forbidden_names and g not in forbidden_groups
            if r.get('aug_given') and (token:=roman_word(r['aug_given'])):
                folds.union('group:'+g,'given:'+token)
            item=donor(r,bank)
            if item:
                kind,tokens,key=item
                if kind==2:folds.union('group:'+g,'given:'+key)
                if kind==1 and not sizes[kind][key]:
                    item_audit={'text':r['text'],'country':r.get('country'),'source':r['source'],
                        'is_synthetic':r['is_synthetic'],'tokens':tokens,'key':sha_text(g)}
                    audit.append(item_audit);audit=sorted(audit,key=lambda x:x['key'])[:20]
                sizes[kind][key]+=1;counts[f'donor_rows_{kind}']+=1
            if counts['rows']%1000000==0:print('AUDIT',counts['rows'],flush=True)
    assert digest.hexdigest()==manifest['splits']['train']['sha256']
    assert counts['rows']==manifest['splits']['train']['rows']
    for key in list(folds.parents):folds.parents[key]=folds.root(key)
    save(OUT/'fold_components.json',folds.parents)
    save(OUT/'train_profile_audit.json',{'train_sha256':digest.hexdigest(),**dict(counts),
        'unique_donor_keys':[len(s) for s in sizes],'C_sample':audit,
        'C_definition':'class0 + F0 + country CN/HK/TW/MO; weak regional-source supervision, not verified linguistic gold',
        'W_definition':'class2 + exactly two whitespace tokens + noninitial Roman first token',
        'forbidden_common_or_held_name_and_group_overlap':0})
    print('PROFILE AUDIT COMPLETE',dict(counts),[len(s) for s in sizes],flush=True)
    stats=[empty_counts() for _ in range(3)];by_fold=np.zeros((3,3),dtype=np.int64)
    for n,rows in enumerate(base.batches(DATA/'train.jsonl',size=10000)):
        for r in rows:
            item=donor(r,bank)
            if item:
                kind,tokens,key=item;fold=folds.fold(r['group_id'])
                add_counts(stats[fold],kind,tokens,1/sizes[kind][key]);by_fold[fold,kind]+=1
        if (n+1)%50==0:print('PROFILE COUNTS',(n+1)*10000,flush=True)
    assert np.all(by_fold>0)
    profiles=[]
    for excluded in range(3):
        counts_without=[sum(stats[f][n] for f in range(3) if f!=excluded) for n in range(4)]
        profiles.append(CharacterProfiles.from_counts(counts_without))
    full=CharacterProfiles.from_counts([sum(stats[f][n] for f in range(3)) for n in range(4)])
    joblib.dump(full,OUT/'full_profile.joblib',compress=3)
    joblib.dump(profiles,OUT/'oof_profiles.joblib',compress=3)
    save(OUT/'profile_fit.json',{'donor_rows_by_fold_K_C_W':by_fold.tolist(),'alphabet_size':A,
        'max_ngram_order':4,'unigram_alpha':.5,'backoff_mass':5,'folds':3,
        'group_weighting':'K/C total 1 per source group; W total 1 per normalized given token',
        'fold_grouping':'source group union available aug_given and two-token class2 given',
        'excluded_fold_built_from':'explicit sum of the other two folds only','train_sha256':digest.hexdigest()})
    del stats,sizes;gc.collect()
    meta=read(REFERENCE/'roles/cache/matrix.json');assert meta['train_sha256']==digest.hexdigest()
    raw=np.memmap(OUT/'oof_raw.bin',dtype=np.float64,mode='w+',shape=(meta['rows'],6))
    assignment=np.memmap(OUT/'oof_folds.bin',dtype=np.int8,mode='w+',shape=(meta['rows'],))
    total=np.zeros(6);squares=np.zeros(6);offset=0;checks=[]
    for rows in base.batches(DATA/'train.jsonl',size=10000):
        groupfold=np.array([folds.fold(r['group_id']) for r in rows],dtype=np.int8)
        values=np.zeros((len(rows),6))
        for fold in range(3):
            ids=np.flatnonzero(groupfold==fold)
            if len(ids):values[ids]=profiles[fold].features([rows[i]['text'] for i in ids],bank)
        raw[offset:offset+len(rows)]=values;assignment[offset:offset+len(rows)]=groupfold
        total+=values.sum(axis=0);squares+=(values*values).sum(axis=0)
        if offset%500000==0:
            for i in range(min(5,len(rows))):
                assert np.array_equal(values[i],profiles[groupfold[i]].features([rows[i]['text']],bank)[0])
            checks.append({'first_line':offset+1,'OOF_profile_assignment_parity':'pass'})
            print('OOF FEATURES',offset,flush=True)
        offset+=len(rows)
    assert offset==meta['rows'];raw.flush();assignment.flush()
    scale=np.maximum(np.sqrt(np.maximum(squares/offset-(total/offset)**2,0)),.05)
    save(OUT/'scaling.json',{'std':scale.tolist(),'mean':(total/offset).tolist(),
        'with_mean':False,'std_floor':.05,'clip':[-5,5],'fixed_gain':.25,'fit_on':'OOF train only'})
    base_vectorizer=joblib.load(REFERENCE/'roles/vectorizer.joblib')
    previous.OUT=REFERENCE;x,y,_=previous.load_cache('roles')
    handles={};nnz=Counter()
    for mode in MODES:
        folder=OUT/mode/'cache';folder.mkdir(parents=True,exist_ok=True)
        handles[mode]={key:(folder/f'{key}.bin').open('wb') for key in ['data','indices','indptr']}
        np.array([0],np.int32).tofile(handles[mode]['indptr'])
        joblib.dump(StyleVectorizer(base_vectorizer,full,scale,mode),OUT/mode/'vectorizer.joblib',compress=3)
    offset=0
    for rows in base.batches(DATA/'train.jsonl',size=10000):
        n=len(rows);extra=scale_features(raw[offset:offset+n],scale);baseline=x[offset:offset+n]
        assert np.array_equal(y[offset:offset+n],[r['pattern_class'] for r in rows])
        for mode in MODES:
            new=hstack([baseline,csr_matrix(extra[:,INDICES[mode]])],format='csr')
            if offset in (0,10000,2500000,3800000):
                wrapper=joblib.load(OUT/mode/'vectorizer.joblib')
                for j in range(3):
                    expected=wrapper.transform([rows[j]['text']],profile=profiles[assignment[offset+j]])
                    diff=new[j]-expected
                    assert not diff.nnz or np.max(np.abs(diff.data))<1e-12
                checks.append({'mode':mode,'first_line':offset+1,'cache_vs_fold_specific_direct':'pass'})
            new.data.tofile(handles[mode]['data']);new.indices.astype(np.int32).tofile(handles[mode]['indices'])
            assert nnz[mode]+new.nnz<np.iinfo(np.int32).max
            (new.indptr[1:].astype(np.int64)+nnz[mode]).astype(np.int32).tofile(handles[mode]['indptr'])
            nnz[mode]+=new.nnz
        offset+=n
        if offset%500000==0:print('AUGMENTED CSR',offset,dict(nnz),flush=True)
    for mode in MODES:
        for f in handles[mode].values():f.close()
        save(OUT/mode/'cache/matrix.json',{'rows':offset,'features':meta['features']+len(INDICES[mode]),
            'nnz':nnz[mode],'train_sha256':digest.hexdigest(),'added_features':[NAMES[i] for i in INDICES[mode]],
            'training_extra_representation':'OOF profiles; deployment uses full-train profiles'})
    shutil.copyfile(REFERENCE/'labels.bin',OUT/'labels.bin')
    save(OUT/'cache_verification.json',checks)
    save(OUT/'prepare_complete.json',{'seconds':time.perf_counter()-start,'train_sha256':digest.hexdigest()})


def sha_text(s):return hashlib.sha256(s.encode()).hexdigest()


def load_cache(mode):
    folder=OUT/mode/'cache';m=read(folder/'matrix.json')
    x=csr_matrix((np.memmap(folder/'data.bin',dtype=np.float64,mode='r',shape=(m['nnz'],)),
        np.memmap(folder/'indices.bin',dtype=np.int32,mode='r',shape=(m['nnz'],)),
        np.memmap(folder/'indptr.bin',dtype=np.int32,mode='r',shape=(m['rows']+1,))),
        shape=(m['rows'],m['features']),copy=False)
    y=np.memmap(OUT/'labels.bin',dtype=np.int8,mode='r',shape=(m['rows'],))
    return x,y,m


def fit(mode):
    x,y,meta=load_cache(mode);v=joblib.load(OUT/mode/'vectorizer.joblib')
    model=LinearSVC(C=1,class_weight='balanced',dual=False,tol=1e-4,max_iter=10000,random_state=42,verbose=1)
    print('FIT START',mode,x.shape,x.nnz,flush=True);started=time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning);model.fit(x,y)
    assert not any(issubclass(w.category,ConvergenceWarning) for w in caught),'SVM failed to converge'
    seconds=time.perf_counter()-started;del x,y;gc.collect();ys=[];predictions=[]
    for rows in base.batches(DATA/'validation.jsonl',size=10000):
        ys.extend(r['pattern_class'] for r in rows)
        predictions.extend(model.predict(v.transform([r['text'] for r in rows])).tolist())
    result={'mode':mode,'fit_seconds':seconds,'iterations':int(model.n_iter_),'convergence_warning':False,
        **meta,**base.metric(np.array(ys),np.array(predictions))}
    save(OUT/mode/'validation.json',result)
    joblib.dump({'vectorizer':v,'classifier':model,'config':result,'classes':[0,1,2]},OUT/mode/'model.joblib',compress=3)
    save(OUT/mode/'fit_complete.json',{'model_sha256':sha(OUT/mode/'model.joblib')})
    print('FIT COMPLETE',mode,result['macro_f1'],seconds,flush=True)


def evaluate(mode):
    previous.OUT=OUT
    previous.common_evaluate(joblib.load(OUT/mode/'model.joblib'),OUT/mode)


def run_child(phase,mode=None):
    cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--phase',phase]
    if mode:cmd+=['--model',mode]
    log=OUT/'logs'/f'{phase}_{mode or "shared"}.log';log.parent.mkdir(exist_ok=True)
    with log.open('w',encoding='utf-8') as f:
        process=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        for line in process.stdout:f.write(line);f.flush();print(line,end='',flush=True)
        code=process.wait()
    if code:raise RuntimeError(f'{phase} {mode} exited {code}; {log}')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--phase',choices=['prepare','fit','evaluate'])
    parser.add_argument('--model',choices=MODES);parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args()
    if args.self_check:self_check();fold_self_check();return
    OUT.mkdir(parents=True,exist_ok=True)
    if args.phase:
        if args.phase=='prepare':prepare()
        elif args.phase=='fit':fit(args.model)
        else:evaluate(args.model)
        return
    started=time.perf_counter();manifest=read(DATA/'manifest.json')
    assert manifest==read(REFERENCE/'protocol.json')['dataset_manifest']
    protocol={'date':'2026-12-04','dataset_manifest':manifest,'baseline':'svm_kr3_revision_20261204/roles',
        'models':MODES,'extra_indices':INDICES,'feature_names':NAMES,'external_western_dictionary':False,
        'memory_monitoring':False,'source_rows_modified':False,'profile_folds':3,
        'C_profile':'train class0 F0 CN/HK/TW/MO; weak source supervision, not verified Chinese-language labels',
        'W_profile':'train class2 exactly two tokens, first noninitial Roman token only',
        'numeric_scaling':'OOF train std only, no centering, floor .05, clip [-5,5], fixed gain .25',
        'base_features':'original role vector unchanged; append selected numeric columns; no new global L2 normalization',
        'svm':{'C':1,'class_weight':'balanced','dual':False,'tol':1e-4,'max_iter':10000,'seed':42},
        'selection':'validation macro-F1 across reference and three variants; exact ties prefer fewer features',
        'test_history':'common test and errors already inspected; fixed benchmark comparison, not blind independent evaluation'}
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
    save(OUT/'protocol.json',protocol)
    ref=OUT/'reference';ref.mkdir(exist_ok=True)
    assert read(REFERENCE/'roles/common_metrics.json')['sha256']==manifest['benchmarks'][0]['sha256']
    for name in ['validation.json','common_metrics.json','common_predictions.jsonl','common_errors.json','common_verification.json']:
        shutil.copyfile(REFERENCE/'roles'/name,ref/name)
    save(ref/'provenance.json',{'model_sha256':sha(REFERENCE/'roles/model.joblib'),
        'validation_sha256':sha(REFERENCE/'roles/validation.json'),'model_path':str(REFERENCE/'roles/model.joblib')})
    if not (OUT/'prepare_complete.json').exists():run_child('prepare')
    for mode in MODES:
        marker=OUT/mode/'fit_complete.json'
        if not marker.exists():run_child('fit',mode)
        else:assert read(marker)['model_sha256']==sha(OUT/mode/'model.joblib')
    validations={'reference':read(ref/'validation.json'),**{m:read(OUT/m/'validation.json') for m in MODES}}
    selected=max(validations,key=lambda m:(validations[m]['macro_f1'],-validations[m]['features']))
    frozen={'selected_variant':selected,'validation':validations,'test_used_for_selection_this_run':False,
        'external_dictionary_used':False,'train_sha256':manifest['splits']['train']['sha256']}
    if not (OUT/'selection_frozen.json').exists():save(OUT/'selection_frozen.json',frozen)
    else:assert read(OUT/'selection_frozen.json')==frozen
    print('SELECTION FROZEN',selected,flush=True)
    for mode in MODES:
        if not (OUT/mode/'common_verification.json').exists():run_child('evaluate',mode)
    save(OUT/'comparison.json',{'protocol':protocol,'selection':frozen,'reference':read(ref/'common_metrics.json'),
        'models':{m:{'validation':validations[m],'common':read(OUT/m/'common_metrics.json')} for m in MODES},
        'total_seconds':time.perf_counter()-started})
    print('ALL COMPLETE',selected,round(time.perf_counter()-started,1),flush=True)


if __name__=='__main__':main()
