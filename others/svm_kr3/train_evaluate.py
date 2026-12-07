"""Unmodified names-v004-kr3, character TF-IDF + native LinearSVC (3-class)."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import warnings

import joblib
import numpy as np
from scipy.sparse import csr_matrix, vstack
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             average_precision_score, roc_auc_score)
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'others/svm'))
from train_evaluate import normalize, group_key, binary_metrics

DATA = ROOT/'data/names-v004-kr3'
OUT = ROOT/'outputs/svm_kr3'
CACHE = OUT/'cache'
PARAMS = dict(analyzer='char_wb', ngram_range=(1, 4), lowercase=False,
              strip_accents='unicode')


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def batches(path, size=20000):
    batch=[]
    with path.open('rb') as stream:
        for line in stream:
            r=json.loads(line)
            if type(r['pattern_class']) is not int or r['pattern_class'] not in (0,1,2):
                raise ValueError('Invalid pattern_class')
            normalize(r['text'])
            batch.append(r)
            if len(batch)==size:
                yield batch
                batch=[]
    if batch:
        yield batch


def vectorizer_from_stats(df, tf, n, min_df=3, max_features=100000):
    # Match CountVectorizer's alphabetical vocabulary and frequency-based pruning.
    terms=np.array(sorted(df), dtype=object)
    eligible=np.array([df[t]>=min_df for t in terms])
    positions=np.flatnonzero(eligible)
    if len(positions)>max_features:
        freq=np.array([tf[t] for t in terms[eligible]], dtype=np.int64)
        keep=(-freq).argsort()[:max_features]
        positions=np.sort(positions[keep])
    chosen=terms[positions].tolist()
    vocab={term:i for i,term in enumerate(chosen)}
    vectorizer=TfidfVectorizer(**PARAMS, vocabulary=vocab, sublinear_tf=True, dtype=np.float32)
    vectorizer.fit([''])  # Initialize public fixed-vocabulary API, then install train-only IDF.
    frequency=np.array([df[t] for t in chosen],dtype=np.float32)
    idf=np.full_like(frequency,n+1)/(frequency+1)
    np.log(idf,out=idf)
    idf+=1
    vectorizer.idf_=idf
    return vectorizer


def fit_features():
    started=time.perf_counter();df,tf=Counter(),Counter();n=0
    for rows in batches(DATA/'train.jsonl'):
        counter=CountVectorizer(**PARAMS,dtype=np.int32)
        x=counter.fit_transform([normalize(r['text']) for r in rows])
        names=counter.get_feature_names_out()
        docs=np.bincount(x.indices,minlength=len(names))
        frequencies=np.asarray(x.sum(axis=0)).ravel()
        df.update({str(t):int(v) for t,v in zip(names,docs)})
        tf.update({str(t):int(v) for t,v in zip(names,frequencies)})
        n+=len(rows)
        if n%500000==0: print('TRAIN DF',n,'seconds',round(time.perf_counter()-started,1),flush=True)
    v=vectorizer_from_stats(df,tf,n)
    joblib.dump(v,OUT/'vectorizer.joblib',compress=3)
    save(OUT/'feature_fit.json',{'train_rows':n,'features':len(v.vocabulary_),
         'seconds':time.perf_counter()-started,'min_df':3,'max_features':100000,
         'analyzer':'char_wb','ngram_range':[1,4],'sublinear_tf':True,
         'dtype':'float32 TF-IDF, cast to float64 for native liblinear',
         'implementation':'Exact train-global document/term counts aggregated in batches; train-only IDF'})
    print('FEATURE FIT COMPLETE',n,len(v.vocabulary_),flush=True)
    return v


def build_matrix(v):
    """Append CSR arrays to disk; liblinear reads float64 CSR without a dense conversion."""
    started=time.perf_counter();n,nnz=0,0
    digest=hashlib.sha256()
    # Fingerprint immutable source independently of the previous audit.
    with (DATA/'train.jsonl').open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):digest.update(block)
    with (CACHE/'data.bin').open('wb') as fd,(CACHE/'indices.bin').open('wb') as fi,\
         (CACHE/'indptr.bin').open('wb') as fp,(CACHE/'labels.bin').open('wb') as fy:
        np.array([0],dtype=np.int32).tofile(fp)
        for rows in batches(DATA/'train.jsonl'):
            x=v.transform([normalize(r['text']) for r in rows])
            x.data.astype(np.float64).tofile(fd)
            x.indices.astype(np.int32).tofile(fi)
            (x.indptr[1:].astype(np.int64)+nnz).astype(np.int32).tofile(fp)
            np.array([r['pattern_class'] for r in rows],dtype=np.int8).tofile(fy)
            nnz+=x.nnz;n+=len(rows)
            if nnz>=np.iinfo(np.int32).max:raise ValueError('CSR exceeds int32 range')
            if n%500000==0:print('TRAIN CSR',n,nnz,'seconds',round(time.perf_counter()-started,1),flush=True)
    m={'rows':n,'features':len(v.vocabulary_),'nnz':nnz,'sha256':digest.hexdigest(),
       'seconds':time.perf_counter()-started,'csr_bytes':sum((CACHE/f).stat().st_size for f in ['data.bin','indices.bin','indptr.bin','labels.bin'])}
    expected=json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))['splits']['train']
    assert n==expected['rows'] and m['sha256']==expected['sha256']
    save(CACHE/'matrix.json',m)
    return m


def load_matrix(meta):
    data=np.memmap(CACHE/'data.bin',dtype=np.float64,mode='r',shape=(meta['nnz'],))
    indices=np.memmap(CACHE/'indices.bin',dtype=np.int32,mode='r',shape=(meta['nnz'],))
    indptr=np.memmap(CACHE/'indptr.bin',dtype=np.int32,mode='r',shape=(meta['rows']+1,))
    x=csr_matrix((data,indices,indptr),shape=(meta['rows'],meta['features']),copy=False)
    y=np.memmap(CACHE/'labels.bin',dtype=np.int8,mode='r',shape=(meta['rows'],))
    return x,y


def metric(y,pred):
    return {'n':len(y),'accuracy':float(np.mean(y==pred)),
            'macro_f1':float(f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)),
            'weighted_f1':float(f1_score(y,pred,labels=[0,1,2],average='weighted',zero_division=0)),
            'confusion_matrix':confusion_matrix(y,pred,labels=[0,1,2]).tolist(),
            'classification_report':classification_report(y,pred,labels=[0,1,2],
                target_names=['non_korean','korean','mixed'],output_dict=True,zero_division=0)}


def validation_matrix(v):
    blocks=[];ys=[]
    for rows in batches(DATA/'validation.jsonl'):
        blocks.append(v.transform([normalize(r['text']) for r in rows]))
        ys.extend(r['pattern_class'] for r in rows)
    return vstack(blocks,format='csr'),np.array(ys,dtype=np.int8)


def train_candidates(v,meta):
    x,y=load_matrix(meta)
    xv,yv=validation_matrix(v)
    configs=[(1.0,None),(0.3,None),(3.0,None),(1.0,'balanced')]
    trials=[];best=-1
    for i,(c,weight) in enumerate(configs):
        model=LinearSVC(C=c,class_weight=weight,dual=False,max_iter=10000,tol=1e-4,random_state=42)
        print('FIT START',c,weight,x.shape,'nnz',x.nnz,flush=True)
        started=time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            model.fit(x,y)
        convergence=any(issubclass(w.category,ConvergenceWarning) for w in caught)
        seconds=time.perf_counter()-started
        pred=model.predict(xv)
        result={'C':c,'class_weight':weight or 'none','fit_seconds':seconds,
                'iterations':int(model.n_iter_),'convergence_warning':convergence,**metric(yv,pred)}
        trials.append(result)
        save(OUT/'validation_trials.json',trials)
        print('FIT COMPLETE',json.dumps({k:result[k] for k in ['C','class_weight','fit_seconds','iterations','macro_f1','accuracy','convergence_warning']}),flush=True)
        if not convergence and result['macro_f1']>best:
            best=result['macro_f1']
            joblib.dump({'vectorizer':v,'classifier':model,'config':result,
                         'classes':[0,1,2],'prediction':'argmax of raw one-vs-rest margins'},OUT/'model.joblib',compress=3)
        del model;gc.collect()
    if best<0:raise RuntimeError('No converged candidate')
    selected=joblib.load(OUT/'model.joblib')
    frozen={'selected':selected['config'],'selection':'validation macro-F1, raw-margin argmax',
            'trials':trials,'train_sha256':meta['sha256'],
            'dataset_unchanged':True,'no_rows_removed':True,'no_label_changes':True,
            'test_seen_for_model_selection':False,'pcss_used_for_training':False}
    save(OUT/'selection_frozen.json',frozen)
    print('SELECTION FROZEN',selected['config']['C'],selected['config']['class_weight'],flush=True)
    return selected


def evaluate(bundle):
    v,model=bundle['vectorizer'],bundle['classifier']
    y_all=[];pred_all=[];scores_all=[];real=[];source=[];rule=[]
    errors=[];metadata=[];digest=hashlib.sha256();started=time.perf_counter()
    with (DATA/'test.jsonl').open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):digest.update(block)
    with (OUT/'test_predictions.jsonl').open('w',encoding='utf-8') as stream:
        offset=0
        for rows in batches(DATA/'test.jsonl'):
            margins=model.decision_function(v.transform([normalize(r['text']) for r in rows]))
            pred=np.argmax(margins,axis=1)
            y_all.extend(r['pattern_class'] for r in rows);pred_all.extend(pred.tolist());scores_all.append(margins)
            for j,(r,pp,ss) in enumerate(zip(rows,pred,margins)):
                gap=float(np.sort(ss)[-1]-np.sort(ss)[-2])
                record={'test_line':offset+j+1,**r,'predicted_class':int(pp),
                        'svm_margins':ss.tolist(),'margin_gap':gap}
                stream.write(json.dumps(record,ensure_ascii=False)+'\n')
                if pp!=r['pattern_class']:errors.append(record)
                real.append(not r['is_synthetic']);source.append(r['source']);rule.append(r['class_basis'])
            offset+=len(rows)
    y=np.array(y_all);pred=np.array(pred_all);scores=np.vstack(scores_all);real=np.array(real)
    errors.sort(key=lambda r:r['margin_gap'],reverse=True)
    save(OUT/'test_errors.json',errors)
    result={'test':metric(y,pred),'test_sha256':digest.hexdigest(),
            'predict_write_seconds':time.perf_counter()-started,'error_count':len(errors),
            'real_test':metric(y[real],pred[real]),'synthetic_test':metric(y[~real],pred[~real]),
            'by_source':{},'by_rule':{}}
    result['one_vs_rest_ranking']={str(c):{'average_precision':float(average_precision_score(y==c,scores[:,c])),
                                        'roc_auc':float(roc_auc_score(y==c,scores[:,c]))} for c in range(3)}
    for field,values in [('by_source',source),('by_rule',rule)]:
        values=np.array(values)
        for name in sorted(set(values)):
            mask=values==name;result[field][str(name)]=metric(y[mask],pred[mask])
    # Same supplied labels, two explicit binary projections; neither changes the three-class truth.
    result['binary_projections']={
        'strict_class1':binary_metrics((y==1).astype(int),(pred==1).astype(float),0.5,probability=False),
        'include_mixed':binary_metrics((y!=0).astype(int),(pred!=0).astype(float),0.5,probability=False)}
    audit=json.loads((ROOT/'outputs/kr3_audit/summary.json').read_text(encoding='utf-8'))
    result['dataset_audit']=audit
    return result


def external_tests(bundle,result):
    v,model=bundle['vectorizer'],bundle['classifier']
    benchmark=[json.loads(s) for s in (ROOT/'data/wikidata/test.jsonl').read_text(encoding='utf-8').splitlines()]
    margins=model.decision_function(v.transform([normalize(r['name']) for r in benchmark]));pred=margins.argmax(axis=1)
    y=np.array([r['label'] for r in benchmark])
    result['common_binary_benchmark']={
        'strict_class1':binary_metrics(y,(pred==1).astype(float),0.5,probability=False),
        'include_mixed':binary_metrics(y,(pred!=0).astype(float),0.5,probability=False),
        'predicted_classes':{str(k):int(np.sum(pred==k)) for k in range(3)}}
    pcss=json.loads((ROOT/'data/pcss/pcss.llm_names.json').read_text(encoding='utf-8'))
    ys=[];pp=[];names=[]
    from train_evaluate import score_value
    for r in pcss:
        s=score_value(r.get('score'))
        if s is not None:ys.append(int(s>=0.5));names.append(r['name'])
    del pcss;gc.collect()
    with (OUT/'pcss_predictions.jsonl').open('w',encoding='utf-8') as stream:
        for start in range(0,len(names),20000):
            part=names[start:start+20000]
            p=model.predict(v.transform([normalize(n) for n in part]))
            pp.extend(p.tolist())
            for j,(name,pr) in enumerate(zip(part,p)):
                stream.write(json.dumps({'name':name,'llm_reference_label':ys[start+j],
                                         'predicted_class':int(pr)},ensure_ascii=False)+'\n')
    yy=np.array(ys);pp=np.array(pp)
    result['pcss_binary_reference']={'strict_class1':binary_metrics(yy,(pp==1).astype(float),0.5,probability=False),
        'include_mixed':binary_metrics(yy,(pp!=0).astype(float),0.5,probability=False),
        'predicted_classes':{str(k):int(np.sum(pp==k)) for k in range(3)},
        'reference_is_not_three_class_gold':True}


def verify(result):
    counts=np.zeros((3,3),dtype=int);errors=0
    bundle=joblib.load(OUT/'model.joblib');sample=[]
    with (OUT/'test_predictions.jsonl').open(encoding='utf-8') as stream:
        for i,line in enumerate(stream):
            r=json.loads(line);counts[r['pattern_class'],r['predicted_class']]+=1
            errors+=r['pattern_class']!=r['predicted_class']
            if i%10000==0:sample.append(r)
    assert counts.tolist()==result['test']['confusion_matrix']
    assert errors==len(json.loads((OUT/'test_errors.json').read_text(encoding='utf-8')))
    x=bundle['vectorizer'].transform([normalize(r['text']) for r in sample])
    assert np.array_equal(bundle['classifier'].predict(x),[r['predicted_class'] for r in sample])
    manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    verified={}
    for split in ['train','validation','test']:
        h=hashlib.sha256()
        with (DATA/f'{split}.jsonl').open('rb') as stream:
            for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
        assert h.hexdigest()==manifest['splits'][split]['sha256']
        verified[split]='sha256 unchanged'
    save(OUT/'verification.json',{'source_files':verified,'saved_confusion_matrix':'pass',
        'saved_error_count':errors,'reloaded_model_prediction_parity':'pass'})


def self_check():
    texts=[normalize(s) for s in ['Kim Min Soo','Min Soo Kim','David Lee','Lee David','John Park','Park John']]
    df,tf=Counter(),Counter()
    for part in [texts[:2],texts[2:]]:
        cv=CountVectorizer(**PARAMS,dtype=np.int32);x=cv.fit_transform(part);terms=cv.get_feature_names_out()
        df.update({str(t):int(z) for t,z in zip(terms,np.bincount(x.indices,minlength=len(terms)))})
        tf.update({str(t):int(z) for t,z in zip(terms,np.asarray(x.sum(axis=0)).ravel())})
    actual=vectorizer_from_stats(df,tf,len(texts),min_df=2,max_features=15)
    expected=TfidfVectorizer(**PARAMS,min_df=2,max_features=15,sublinear_tf=True,dtype=np.float32)
    xe=expected.fit_transform(texts);xa=actual.transform(texts)
    assert np.array_equal(actual.get_feature_names_out(),expected.get_feature_names_out())
    assert np.allclose(xe.toarray(),xa.toarray(),atol=1e-7)
    assert normalize(' KIM\tMIN ')=='kim min'
    test=metric(np.array([0,1,2]),np.array([0,2,2]))
    assert test['confusion_matrix']==[[1,0,0],[0,0,1],[0,0,1]]
    print('SELF CHECK PASS: chunked statistics reproduce sklearn TF-IDF, normalization, confusion counts',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check',action='store_true')
    parser.add_argument('--reuse-features',action='store_true')
    parser.add_argument('--evaluate-only',action='store_true')
    args=parser.parse_args()
    if args.self_check:self_check();return
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(exist_ok=True)
    started=time.perf_counter()
    if args.evaluate_only:
        bundle=joblib.load(OUT/'model.joblib')
    else:
        v=joblib.load(OUT/'vectorizer.joblib') if args.reuse_features else fit_features()
        meta=json.loads((CACHE/'matrix.json').read_text(encoding='utf-8')) if args.reuse_features else build_matrix(v)
        bundle=train_candidates(v,meta)
    result=evaluate(bundle)
    result['selection']=json.loads((OUT/'selection_frozen.json').read_text(encoding='utf-8'))
    result['feature_fit']=json.loads((OUT/'feature_fit.json').read_text(encoding='utf-8'))
    result['matrix']=json.loads((CACHE/'matrix.json').read_text(encoding='utf-8'))
    result['environment']={'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__}
    save(OUT/'metrics.json',result)
    print('PRIMARY TEST COMPLETE',json.dumps(result['test']),flush=True)
    external_tests(bundle,result)
    result['total_seconds']=time.perf_counter()-started
    save(OUT/'metrics.json',result)
    verify(result)
    print('ALL COMPLETE',result['total_seconds'],flush=True)


if __name__=='__main__':main()
