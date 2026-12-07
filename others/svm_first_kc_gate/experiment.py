"""One fixed first-candidate K-C gate; retrain the same cost-2 Linear SVM."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import scipy
from scipy.sparse import csr_matrix
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC
from others.svm_style_profiles import experiment as old
from others.svm_first_kc_gate.features import FirstKCGatedVectorizer, first_candidate, blocked_positions, self_check

OUT = ROOT/'outputs/svm_first_kc_gate_20261207'
SOURCE = old.OUT
REFERENCE = ROOT/'outputs/svm_cost_diversity_20261206/cost200'
DATA, COMMON = old.DATA, old.COMMON
read, save, sha = old.read, old.save, old.sha


def load_cache():
    x, y, meta = old.load_cache('both')
    values = np.memmap(OUT/'gated_data.bin', dtype=np.float64, mode='r', shape=(meta['nnz'],))
    return csr_matrix((values,x.indices,x.indptr),shape=x.shape,copy=False), y, meta


def prepare():
    self_check()
    manifest = read(DATA/'manifest.json')
    assert manifest == read(SOURCE/'protocol.json')['dataset_manifest']
    x, labels, meta = old.load_cache('both')
    assert meta['train_sha256'] == sha(DATA/'train.jsonl') == manifest['splits']['train']['sha256']
    reference = joblib.load(REFERENCE/'model.joblib')
    v = reference['vectorizer']; wrapper = FirstKCGatedVectorizer(v)
    column = meta['features']-6
    assert meta['added_features'][0] == 'first_body_K_minus_C'
    assert reference['classifier'].n_features_in_ == meta['features']
    shutil.copyfile(SOURCE/'both/cache/data.bin', OUT/'gated_data.bin')
    changed = np.memmap(OUT/'gated_data.bin',dtype=np.float64,mode='r+',shape=(meta['nnz'],))
    active_file = np.memmap(OUT/'first_candidate.bin',dtype=np.uint8,mode='w+',shape=(meta['rows'],))
    profiles = joblib.load(SOURCE/'oof_profiles.joblib')
    folds = old.FoldMap(read(SOURCE/'fold_components.json'))
    counts = np.zeros(3,dtype=np.int64); active_counts = np.zeros(3,dtype=np.int64)
    changed_counts = np.zeros(3,dtype=np.int64); checks = []; offset = 0
    for rows in old.base.batches(DATA/'train.jsonl',size=10000):
        n = len(rows); truth = np.array([r['pattern_class'] for r in rows])
        assert np.array_equal(labels[offset:offset+n],truth)
        active = first_candidate([r['text'] for r in rows],v.surnames)
        active_file[offset:offset+n] = active
        a,b = map(int,x.indptr[[offset,offset+n]])
        ptr = x.indptr[offset:offset+n+1]-a
        blocked = blocked_positions(x.indices[a:b],ptr,active,column)
        affected_rows = np.searchsorted(ptr,blocked,side='right')-1
        assert np.all(~active[affected_rows])
        counts += np.bincount(truth,minlength=3)
        active_counts += np.bincount(truth[active],minlength=3)
        nonzero = x.data[a+blocked] != 0
        changed_counts += np.bincount(truth[affected_rows[nonzero]],minlength=3)
        changed[a+blocked] = 0.
        if offset%100000 == 0:
            for j in [0,n-1]:
                r = rows[j]; fold = folds.fold(r['group_id'])
                expected = wrapper.transform([r['text']],profile=profiles[fold])
                lo,hi = map(int,x.indptr[[offset+j,offset+j+1]])
                actual = csr_matrix((changed[lo:hi],x.indices[lo:hi],np.array([0,hi-lo],np.int32)),shape=(1,meta['features']))
                delta = actual-expected
                assert not delta.nnz or np.max(np.abs(delta.data))<1e-12
                checks.append({'row':offset+j,'OOF_direct_parity':'pass'})
            print('GATE CACHE',offset+n,flush=True)
        offset += n
    assert offset == meta['rows']; changed.flush(); active_file.flush()
    # Check every stored value, not just the direct-transform samples.
    for start in range(0,meta['nnz'],1000000):
        end = min(start+1000000,meta['nnz'])
        other = x.indices[start:end] != column
        assert np.array_equal(changed[start:end][other],x.data[start:end][other])
    params = reference['classifier'].get_params()
    expected_weights = {c:float(sum(counts)/(3*counts[c]))*(2 if c==2 else 1) for c in range(3)}
    assert params['class_weight'] == expected_weights
    save(OUT/'gate_audit.json',{'rows':offset,'features':meta['features'],'stored_nnz':meta['nnz'],
        'gated_column':column,'name':'first_body_K_minus_C','class_counts':counts.tolist(),
        'first_candidate_on_by_class':active_counts.tolist(),
        'nonzero_values_zeroed_by_class':changed_counts.tolist(),
        'other_stored_values_bitwise_unchanged':True,'OOF_checks':checks,
        'scale':'frozen original OOF-train std; no recentering/rescaling/renormalization',
        'surnames':sorted(v.surnames),'base_vectorizer_hash':joblib.hash(v)})
    save(OUT/'prepare_complete.json',{'gated_data_sha256':sha(OUT/'gated_data.bin'),
         'gate_sha256':sha(OUT/'first_candidate.bin'),'train_sha256':meta['train_sha256']})
    print('PREPARE COMPLETE',offset,changed_counts.tolist(),flush=True)


def fit():
    x,y,meta = load_cache()
    reference = joblib.load(REFERENCE/'model.joblib')
    params = reference['classifier'].get_params()
    model = LinearSVC(**params)
    assert model.C==1 and model.dual is False and model.random_state==42
    print('FIT START gated',x.shape,x.nnz,flush=True); start=time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(x,y)
    assert not any(issubclass(w.category,ConvergenceWarning) for w in caught)
    seconds=time.perf_counter()-start; del x,y;gc.collect()
    v=FirstKCGatedVectorizer(reference['vectorizer'])
    ys,pred=[],[]
    for rows in old.base.batches(DATA/'validation.jsonl',size=10000):
        ys.extend(r['pattern_class'] for r in rows)
        pred.extend(model.predict(v.transform([r['text'] for r in rows])).tolist())
    result={'mode':'gated','features':meta['features'],'train_rows':meta['rows'],
            'stored_nnz':meta['nnz'],'fit_seconds':seconds,'iterations':int(model.n_iter_),
            'convergence_warning':False,'parameters':params,
            **old.base.metric(np.array(ys),np.array(pred))}
    folder=OUT/'gated';folder.mkdir(exist_ok=True)
    save(folder/'validation.json',result)
    joblib.dump({'vectorizer':v,'classifier':model,'classes':[0,1,2],'config':result},folder/'model.joblib',compress=3)
    save(folder/'fit_complete.json',{'model_sha256':sha(folder/'model.joblib')})
    print('FIT COMPLETE gated',result['macro_f1'],seconds,flush=True)


def evaluate():
    assert (OUT/'selection_frozen.json').exists()
    old.previous.OUT=OUT
    old.previous.common_evaluate(joblib.load(OUT/'gated/model.joblib'),OUT/'gated')
    reference=[json.loads(s) for s in (OUT/'reference/common_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    current=[json.loads(s) for s in (OUT/'gated/common_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    fixed,regressed=[],[]
    for a,b in zip(reference,current,strict=True):
        assert (a['test_line'],a['text'],a['pattern_class'])==(b['test_line'],b['text'],b['pattern_class'])
        record={**b,'reference_prediction':a['predicted_class'],
                'reference_svm_margins':a['svm_margins'],'reference_margin_gap':a['margin_gap']}
        if a['predicted_class']!=a['pattern_class'] and b['predicted_class']==b['pattern_class']:fixed.append(record)
        if a['predicted_class']==a['pattern_class'] and b['predicted_class']!=b['pattern_class']:regressed.append(record)
    save(OUT/'gated/common_changes_vs_reference.json',{'corrected':fixed,'regressed':regressed})


def child(phase):
    command=[sys.executable,'-u',str(Path(__file__).resolve()),'--phase',phase]
    folder=OUT/'logs';folder.mkdir(exist_ok=True)
    with (folder/f'{phase}.log').open('w',encoding='utf-8') as log:
        proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        for line in proc.stdout:log.write(line);log.flush();print(line,end='',flush=True)
        code=proc.wait()
    if code:raise RuntimeError(f'{phase}: exit {code}; {folder}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['prepare','fit','evaluate'])
    parser.add_argument('--self-check',action='store_true')
    args=parser.parse_args()
    if args.self_check:self_check();return
    OUT.mkdir(parents=True,exist_ok=True)
    if args.phase:
        {'prepare':prepare,'fit':fit,'evaluate':evaluate}[args.phase]()
        return
    start=time.perf_counter(); manifest=read(DATA/'manifest.json')
    assert manifest==read(SOURCE/'protocol.json')['dataset_manifest']
    protocol={'date':'2026-12-07','dataset_manifest':manifest,'reference':str(REFERENCE/'model.joblib'),
        'candidate':'gated','gate':'len(normalized_tokens)>1 and surname_key(first_token) in existing train surnames',
        'only_modified_column':'first_body_K_minus_C; last six numeric columns index0',
        'unchanged':'TF-IDF/IDF/role blocks/position/flags/five other profile columns/OOF folds/profile/old std/gain .25',
        'svm':'exact reference LinearSVC parameters, including class2 cost2; no sample_weight; refit from scratch',
        'selection':'validation Macro F1, exact tie reference; freeze before new common predictions',
        'common_evaluation':'candidate always evaluated for fixed ablation, regardless of validation selection',
        'test_history':'hypothesis arose from prior common-test posthoc sensitivity; not blind research evaluation',
        'source_rows_modified':False,'new_dictionary':False,'pcss_training':False,'memory_monitoring':False,
        'cache':'new data values only; source indices/indptr/labels shared readonly; explicit zeros retained'}
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
    else:save(OUT/'protocol.json',protocol)
    sources={'reference_model':REFERENCE/'model.joblib','reference_validation':REFERENCE/'validation.json',
        'reference_common':REFERENCE/'common_predictions.jsonl','source_vectorizer':SOURCE/'both/vectorizer.joblib',
        'source_data':SOURCE/'both/cache/data.bin','source_indices':SOURCE/'both/cache/indices.bin',
        'source_indptr':SOURCE/'both/cache/indptr.bin','source_labels':SOURCE/'labels.bin',
        'source_folds':SOURCE/'oof_folds.bin','source_fold_components':SOURCE/'fold_components.json',
        'source_oof_profiles':SOURCE/'oof_profiles.joblib','source_scaling':SOURCE/'scaling.json',
        'style_code':ROOT/'others/svm_style_profiles/features.py',
        'role_code':ROOT/'others/svm_kr3_roles/features.py','gate_code':Path(__file__).with_name('features.py')}
    if not (OUT/'provenance.json').exists():
        save(OUT/'provenance.json',{k:{'path':str(p),'sha256':sha(p)} for k,p in sources.items()})
    save(OUT/'environment.json',{'python':platform.python_version(),'sklearn':sklearn.__version__,
         'numpy':np.__version__,'scipy':scipy.__version__})
    ref=OUT/'reference';ref.mkdir(exist_ok=True)
    for name in ['validation.json','common_metrics.json','common_predictions.jsonl','common_errors.json','common_verification.json']:
        if not (ref/name).exists():shutil.copyfile(REFERENCE/name,ref/name)
    if not (OUT/'prepare_complete.json').exists():child('prepare')
    if not (OUT/'gated/fit_complete.json').exists():child('fit')
    assert read(OUT/'gated/fit_complete.json')['model_sha256']==sha(OUT/'gated/model.joblib')
    scores={m:read(OUT/m/'validation.json') for m in ['reference','gated']}
    selected=max(scores,key=lambda m:scores[m]['macro_f1'])
    frozen={'selected_variant':selected,'validation':scores,'test_metrics_used_for_selection':False,
        'training_input':manifest['splits']['train'],'test_informed_hypothesis':True}
    if (OUT/'selection_frozen.json').exists():assert read(OUT/'selection_frozen.json')==frozen
    else:save(OUT/'selection_frozen.json',frozen)
    print('SELECTION FROZEN',selected,flush=True)
    if not (OUT/'gated/common_changes_vs_reference.json').exists():child('evaluate')
    save(OUT/'comparison.json',{'protocol':protocol,'selection':frozen,
        'common':{m:read(OUT/m/'common_metrics.json') for m in scores},
        'total_seconds':time.perf_counter()-start})
    print('ALL COMPLETE',selected,round(time.perf_counter()-start,1),flush=True)


if __name__=='__main__':main()
