"""Position-only collision removal against the existing cost-2 SVM."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
import scipy
from scipy.sparse import csr_matrix
from sklearn.feature_extraction import DictVectorizer
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC
import sklearn
from others.svm_style_profiles import experiment as old
from others.svm_kc_position.features import AblationVectorizer, position_dict, self_check
from others.svm_kr3_roles.features import normalized

# User narrowed the ongoing run after no_kc completed; the active exact-position
# child keeps running. New children must not start the cancelled combined fit.
MODES = ['exact_position']

OUT = ROOT/'outputs/svm_kc_position_20261207'
SOURCE, DATA, COMMON = old.OUT, old.DATA, old.COMMON
REFERENCE = ROOT/'outputs/svm_cost_diversity_20261206/cost200'
read,save,sha = old.read,old.save,old.sha


def prepare():
    self_check()
    manifest=read(DATA/'manifest.json')
    reference=joblib.load(REFERENCE/'model.joblib')
    frozen=reference['vectorizer']
    common=read_lines(COMMON)+read_lines(COMMON.parent/'held_out_variants.jsonl')
    forbidden_names={normalized(r['text']) for r in common}
    forbidden_groups={r['group_id'] for r in common}
    keys=set();counts=Counter();overlap=Counter();digest=hashlib.sha256()
    with (DATA/'train.jsonl').open('rb') as f:
        for n,line in enumerate(f,1):
            digest.update(line);r=json.loads(line)
            keys.update(position_dict(r['text']))
            counts[r['pattern_class']]+=1
            overlap['name']+=normalized(r['text']) in forbidden_names
            overlap['group']+=r['group_id'] in forbidden_groups
            if n%1000000==0: print('POSITION TRAIN VOCAB',n,len(keys),flush=True)
    assert digest.hexdigest()==manifest['splits']['train']['sha256']
    assert n==manifest['splits']['train']['rows'] and not any(overlap.values())
    position=DictVectorizer(sort=True).fit([{key:1. for key in sorted(keys)}])
    assert len(set(position.vocabulary_.values()))==len(keys)
    assert position.vocabulary_['first_suffix4=ilar']!=position.vocabulary_['last_suffix4=gong']
    joblib.dump(position,OUT/'position_vectorizer.joblib',compress=3)
    save(OUT/'position_vocabulary_audit.json',{'train_rows':n,'train_sha256':digest.hexdigest(),
        'position_features':len(keys),'observed_keys_sha256':hashlib.sha256('\n'.join(sorted(keys)).encode()).hexdigest(),
        'class_counts':[counts[c] for c in range(3)],'common_and_held_overlap':dict(overlap),
        'fit':'all position keys from train strings only; no labels used for vocabulary; no min-frequency pruning',
        'unseen_inference_keys':'ignored; token_count and initial_fraction remain registered',
        'collision_free':True,'ilar_gong_distinct':True})
    wrappers={m:AblationVectorizer(frozen,position if m!='no_kc' else None,m) for m in MODES}
    handles={};nnz=Counter();features={};checks=[];offset=0
    for mode in MODES:
        folder=OUT/mode/'cache';folder.mkdir(parents=True,exist_ok=True)
        handles[mode]={k:(folder/f'{k}.bin').open('wb') for k in ['data','indices','indptr']}
        np.array([0],np.int32).tofile(handles[mode]['indptr'])
        joblib.dump(wrappers[mode],OUT/mode/'vectorizer.joblib',compress=3)
    x,y,meta=old.load_cache('both')
    assert meta['train_sha256']==digest.hexdigest()
    profiles=joblib.load(SOURCE/'oof_profiles.joblib')
    folds=old.FoldMap(read(SOURCE/'fold_components.json'))
    for rows in old.base.batches(DATA/'train.jsonl',size=10000):
        size=len(rows);texts=[r['text'] for r in rows]
        assert np.array_equal(y[offset:offset+size],np.array([r['pattern_class'] for r in rows]))
        original=x[offset:offset+size]
        matrices={'exact_position':wrappers['exact_position'].adapt(original,texts)}
        for mode,z in matrices.items():
            z.sort_indices();features[mode]=z.shape[1]
            if offset%100000==0:
                for j in [0,size-1]:
                    fold=folds.fold(rows[j]['group_id'])
                    direct=wrappers[mode].transform([texts[j]],profile=profiles[fold])
                    diff=z[j]-direct
                    assert not diff.nnz or np.max(np.abs(diff.data))<1e-12
                    checks.append({'mode':mode,'row':offset+j,'OOF_parity':'pass'})
            z.data.astype(np.float64,copy=False).tofile(handles[mode]['data'])
            z.indices.astype(np.int32,copy=False).tofile(handles[mode]['indices'])
            assert nnz[mode]+z.nnz<np.iinfo(np.int32).max
            (z.indptr[1:].astype(np.int64)+nnz[mode]).astype(np.int32).tofile(handles[mode]['indptr'])
            nnz[mode]+=z.nnz
        offset+=size
        if offset%500000==0: print('POSITION CACHE',offset,dict(nnz),flush=True)
    assert offset==n
    for mode in MODES:
        for f in handles[mode].values():f.close()
        save(OUT/mode/'cache/matrix.json',{'rows':n,'features':features[mode],'nnz':nnz[mode],
             'train_sha256':digest.hexdigest(),'mode':mode,'OOF_features_reused':True})
    save(OUT/'cache_checks.json',checks)
    save(OUT/'prepare_complete.json',{'rows':n,'features':features,'nnz':dict(nnz),
         'cache_hashes':{m:{k:sha(OUT/m/'cache'/f'{k}.bin') for k in ['data','indices','indptr']} for m in MODES},
         'position_sha256':sha(OUT/'position_vectorizer.joblib')})
    print('PREPARE COMPLETE',features,flush=True)


def read_lines(path):
    import json
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]


def load_cache(mode):
    folder=OUT/mode/'cache';meta=read(folder/'matrix.json')
    x=csr_matrix((np.memmap(folder/'data.bin',dtype=np.float64,mode='r',shape=(meta['nnz'],)),
        np.memmap(folder/'indices.bin',dtype=np.int32,mode='r',shape=(meta['nnz'],)),
        np.memmap(folder/'indptr.bin',dtype=np.int32,mode='r',shape=(meta['rows']+1,))),
        shape=(meta['rows'],meta['features']),copy=False)
    labels=np.memmap(SOURCE/'labels.bin',dtype=np.int8,mode='r',shape=(meta['rows'],))
    return x,labels,meta


def fit(mode):
    x,y,meta=load_cache(mode)
    reference=joblib.load(REFERENCE/'model.joblib')
    model=LinearSVC(**reference['classifier'].get_params())
    start=time.perf_counter();print('FIT START',mode,x.shape,x.nnz,flush=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning);model.fit(x,y)
    assert not any(issubclass(w.category,ConvergenceWarning) for w in caught)
    seconds=time.perf_counter()-start
    del x,y;gc.collect()
    v=joblib.load(OUT/mode/'vectorizer.joblib')
    truth=[];prediction=[]
    for rows in old.base.batches(DATA/'validation.jsonl',size=10000):
        truth.extend(r['pattern_class'] for r in rows)
        prediction.extend(model.predict(v.transform([r['text'] for r in rows])).tolist())
    result={**meta,'fit_seconds':seconds,'iterations':int(model.n_iter_),'convergence_warning':False,
            'parameters':model.get_params(),**old.base.metric(np.array(truth),np.array(prediction))}
    save(OUT/mode/'validation.json',result)
    joblib.dump({'vectorizer':v,'classifier':model,'classes':[0,1,2],'config':result},OUT/mode/'model.joblib',compress=3)
    save(OUT/mode/'fit_complete.json',{'model_sha256':sha(OUT/mode/'model.joblib')})
    print('FIT COMPLETE',mode,result['macro_f1'],round(seconds,1),flush=True)


def evaluate(mode):
    assert (OUT/'selection_frozen.json').exists()
    old.previous.OUT=OUT
    old.previous.common_evaluate(joblib.load(OUT/mode/'model.joblib'),OUT/mode)
    ref=read_lines(OUT/'reference/common_predictions.jsonl')
    new=read_lines(OUT/mode/'common_predictions.jsonl')
    corrected=[];regressed=[];wrong_changed=[]
    for a,b in zip(ref,new,strict=True):
        assert (a['test_line'],a['text'],a['pattern_class'])==(b['test_line'],b['text'],b['pattern_class'])
        record={**b,'reference_prediction':a['predicted_class'],'reference_svm_margins':a['svm_margins']}
        old_ok=a['predicted_class']==a['pattern_class'];new_ok=b['predicted_class']==b['pattern_class']
        if not old_ok and new_ok:corrected.append(record)
        if old_ok and not new_ok:regressed.append(record)
        if not old_ok and not new_ok and a['predicted_class']!=b['predicted_class']:wrong_changed.append(record)
    save(OUT/mode/'common_changes_vs_reference.json',{'corrected':corrected,'regressed':regressed,'both_wrong_changed':wrong_changed})


def child(phase,mode=None):
    command=[sys.executable,'-u',str(Path(__file__).resolve()),'--phase',phase]
    if mode:command+=['--model',mode]
    folder=OUT/'logs';folder.mkdir(exist_ok=True)
    with (folder/f'{phase}_{mode or "shared"}.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
        code=process.wait()
    if code:raise RuntimeError(f'{phase} {mode}: exit {code}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['prepare','fit','evaluate'])
    parser.add_argument('--model',choices=MODES)
    parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args()
    if args.self_check:self_check();return
    OUT.mkdir(parents=True,exist_ok=True)
    if args.phase:
        if args.phase=='prepare':prepare()
        elif args.phase=='fit':fit(args.model)
        else:evaluate(args.model)
        return
    started=time.perf_counter();manifest=read(DATA/'manifest.json')
    assert manifest==read(SOURCE/'protocol.json')['dataset_manifest']
    protocol={'date':'2026-12-07','dataset_manifest':manifest,'reference':str(REFERENCE/'model.joblib'),
        'variants':MODES,'no_kc':'cancelled from active comparison after fit completed; artifacts retained only',
        'exact_position':'train-only DictVectorizer replaces 32768 hash bins with unique observed keys; unknown inference keys ignored',
        'normalization':'new position block L2, preserve old position block norm and every other cached value; frozen numeric scales',
        'fixed':'TF-IDF vocabulary/IDF/role blocks/surname bank/OOF profiles/folds/scale; same reference LinearSVC hyperparameters, class2 cost2',
        'training':'original train only; position-only scope, no extra recombinations, no PCSS, no external dictionary, no original source edits',
        'selection':'validation macro F1; exact ties prefer reference; freeze before new common predictions',
        'common':'fixed ablations all evaluated; common already used for hypothesis, not a new blind validation',
        'memory_cost_comparison':False}
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
    else:save(OUT/'protocol.json',protocol)
    sources={'reference_model':REFERENCE/'model.joblib','reference_validation':REFERENCE/'validation.json',
        'reference_common':REFERENCE/'common_predictions.jsonl','source_data':SOURCE/'both/cache/data.bin',
        'source_indices':SOURCE/'both/cache/indices.bin','source_indptr':SOURCE/'both/cache/indptr.bin',
        'labels':SOURCE/'labels.bin','OOF_folds':SOURCE/'oof_folds.bin','OOF_profiles':SOURCE/'oof_profiles.joblib',
        'fold_components':SOURCE/'fold_components.json','scale':SOURCE/'scaling.json',
        'role_code':ROOT/'others/svm_kr3_roles/features.py','style_code':ROOT/'others/svm_style_profiles/features.py',
        'ablation_code':Path(__file__).with_name('features.py')}
    if not (OUT/'provenance.json').exists():save(OUT/'provenance.json',{k:{'path':str(p),'sha256':sha(p)} for k,p in sources.items()})
    save(OUT/'environment.json',{'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'scipy':scipy.__version__})
    ref=OUT/'reference';ref.mkdir(exist_ok=True)
    for name in ['validation.json','common_metrics.json','common_predictions.jsonl','common_errors.json','common_verification.json']:
        if not (ref/name).exists():shutil.copyfile(REFERENCE/name,ref/name)
    if not (OUT/'prepare_complete.json').exists():child('prepare')
    for mode in MODES:
        if not (OUT/mode/'fit_complete.json').exists():child('fit',mode)
        assert read(OUT/mode/'fit_complete.json')['model_sha256']==sha(OUT/mode/'model.joblib')
    vals={m:read(OUT/m/'validation.json') for m in ['reference']+MODES}
    chosen=max(vals,key=lambda m:vals[m]['macro_f1'])
    frozen={'selected_variant':chosen,'validation':vals,'test_used_for_selection_this_run':False,'test_informed_hypothesis':True}
    if (OUT/'selection_frozen.json').exists():assert read(OUT/'selection_frozen.json')==frozen
    else:save(OUT/'selection_frozen.json',frozen)
    print('SELECTION FROZEN',chosen,flush=True)
    for mode in MODES:
        if not (OUT/mode/'common_changes_vs_reference.json').exists():child('evaluate',mode)
    save(OUT/'comparison.json',{'protocol':protocol,'selection':frozen,
        'common':{m:read(OUT/m/'common_metrics.json') for m in vals},'total_seconds':time.perf_counter()-started})
    print('ALL COMPLETE',chosen,round(time.perf_counter()-started,1),flush=True)


if __name__=='__main__':main()
