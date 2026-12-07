"""Recount sources, component isolation, class mass and aligned saved predictions."""
from collections import Counter
from itertools import zip_longest
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from others.svm_cost_diversity import experiment as exp
from others.svm_style_profiles.features import (CharacterProfiles, add_counts, donor, empty_counts)


def main():
    exp.self_check()
    out, old = exp.OUT, exp.old
    comparison = exp.read(out/'comparison.json')
    frozen = exp.read(out/'selection_frozen.json')
    manifest = comparison['protocol']['dataset_manifest']
    for split, info in manifest['splits'].items():
        assert exp.sha(exp.DATA/f'{split}.jsonl') == info['sha256']
    assert exp.sha(exp.COMMON) == manifest['benchmarks'][0]['sha256']
    for key, value in exp.read(out/'provenance.json').items():
        assert exp.sha(exp.SOURCE/'both'/f'{key}.joblib') == value
    folds = old.FoldMap(exp.read(exp.SOURCE/'fold_components.json'))
    v = joblib.load(exp.SOURCE/'both/vectorizer.joblib')
    profiles = joblib.load(exp.SOURCE/'oof_profiles.joblib')
    generated = [json.loads(s) for s in (out/'rejected_augmentation.jsonl').read_text(encoding='utf-8').splitlines()]
    names = {exp.normalized(r['text']) for r in generated}
    assert len(names) == len(generated)
    materials = exp.read(out/'materials.json')
    reference=[json.loads(s) for s in (out/'reference/common_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    common_givens={key[0] for r in reference if (key:=exp.cell(r))}
    baseline_misses=Counter(exp.roman_word(r.get('aug_given','')) for r in reference
                            if r['pattern_class']==2 and r['predicted_class']==1 and exp.cell(r))
    coverage={g:{'word_rows_by_class':[0,0,0],'W_profile_donor_rows':0,'A2_given_rows':0,
                 'baseline_2_to_1':baseline_misses[g]} for g in common_givens}
    purge = exp.read(out/'diagnostic/purge_design.json')
    purge_groups = set(purge['purged_groups']); held_tokens = set(purge['held_tokens']); actual_purge = set()
    pool = [set() for _ in range(3)]
    given_map, counts, cells = {}, Counter(), Counter()
    partition_hash = {0: hashlib.sha256(), 1: hashlib.sha256()}
    partition_counts = Counter(); diag_words = set(); diagnostic_names = set(); diagnostic_korean = set()
    for rows in old.base.batches(exp.DATA/'train.jsonl'):
        for r in rows:
            counts[r['pattern_class']] += 1
            if key := exp.cell(r): cells[key] += 1
            assert exp.normalized(r['text']) not in names
            f = folds.fold(r['group_id'])
            row_tokens={t for w in r['text'].split() if (t:=exp.roman_word(w))}
            if f != 0 and row_tokens & held_tokens: actual_purge.add(r['group_id'])
            for g in row_tokens & common_givens: coverage[g]['word_rows_by_class'][r['pattern_class']] += 1
            if r['pattern_class']==2 and (item:=donor(r,v.surnames)) and item[2] in common_givens:
                coverage[item[2]]['W_profile_donor_rows'] += 1
            if r.get('aug_given') and (g:=exp.roman_word(r['aug_given'])) in common_givens: coverage[g]['A2_given_rows'] += 1
            which = 0 if f==0 else 1 if r['group_id'] not in purge_groups else None
            if which is not None:
                partition_hash[which].update((json.dumps(r, ensure_ascii=False)+os.linesep).encode('utf-8'))
                partition_counts[which] += 1
            if which == 1:
                diag_words.update(row_tokens)
                diagnostic_names.add(exp.normalized(r['text']))
                if token := exp.middle(r): diagnostic_korean.add(token)
            if r.get('class_basis') == 'A2_synthetic_western_given_korean_surname':
                g = exp.roman_word(r['aug_given'])
                if g and g == exp.normalized(r['aug_given']):
                    info = {'fold': f, 'group': r['group_id']}
                    assert g not in given_map or given_map[g] == info
                    given_map[g] = info
                    if token := exp.middle(r): pool[f].add(token)
    assert given_map == materials['givens']
    coverage_summary={'A2_given_types':len(common_givens),
        'any_word_seen_types':sum(any(v['word_rows_by_class']) for v in coverage.values()),
        'W_profile_donor_seen_types':sum(v['W_profile_donor_rows']>0 for v in coverage.values()),
        'A2_given_seen_types':sum(v['A2_given_rows']>0 for v in coverage.values())}
    exp.save(out/'common_component_coverage.json',{'summary':coverage_summary,'given':dict(sorted(coverage.items())),
        'timing':'post-selection analysis only; all original train, not diagnostic subtrain',
        'limit':'word occurrence is not given-role supervision; component reuse is not full-name/group duplication'})
    assert actual_purge == purge_groups
    assert held_tokens == set(sorted((g for g,info in given_map.items() if info['fold']==0),key=exp.rank)[:200])
    assert [sorted(s) for s in pool] == materials['korean_pools']
    assert [counts[c] for c in range(3)] == materials['class_counts']
    for r in generated:
        g, f = r['aug_given'], r['oof_fold']
        assert g in given_map and given_map[g]['fold'] == f
        assert given_map[g]['group'] == r['given_parent_group']
        assert r['korean_component'] in pool[f] and r['aug_surname'] in v.surnames
        assert r['text'].split()[-1] == r['aug_surname']
    overlap_audit = {}; overlap_labels = {}
    for label,path in [('validation',exp.DATA/'validation.jsonl'), ('internal_test',exp.DATA/'test.jsonl'),
                       ('common',exp.COMMON), ('held_variants',exp.COMMON.parent/'held_out_variants.jsonl')]:
        same_name = same_given = 0; label_counts = Counter()
        for rows in old.base.batches(path):
            for r in rows:
                same_name += exp.normalized(r['text']) in names
                if exp.normalized(r['text']) in names: label_counts[r['pattern_class']] += 1
                same_given += bool(r.get('aug_given') and exp.roman_word(r['aug_given']) in given_map)
        overlap_audit[label] = {'generated_name_overlap':same_name,'synthetic_given_overlap':same_given}
        overlap_labels[label] = {str(c):label_counts[c] for c in range(3)}
    assert overlap_audit == exp.read(out/'overlap_audit.json')
    exp.save(out/'rejected_overlap_label_audit.json',{'labels':overlap_labels,
             'timing':'post-selection verification only; never used for training/filtering/selection'})
    assert exp.read(out/'augmentation_audit.json')['used_for_training'] is False
    assert exp.sha(out/'rejected_augmentation.jsonl') == exp.read(out/'augmentation_audit.json')['rejected_sha256']
    expected_weights = exp.combination_weights(cells)
    per_given = Counter(); style_before = Counter(); style_after = Counter()
    for key,count in cells.items():
        per_given[key[0]] += count*expected_weights[key]
        style_before[key[1]] += count
        style_after[key[1]] += count*expected_weights[key]
    assert np.allclose(list(per_given.values()),sum(cells.values())/len(per_given))
    original, labels, original_meta = old.load_cache('both')
    assert original_meta['train_sha256']==manifest['splits']['train']['sha256']
    assert original_meta['rows']==manifest['splits']['train']['rows']
    assert exp.read(exp.SOURCE/'protocol.json')['dataset_manifest']==manifest
    sw = np.memmap(out/'combination_weights.bin',np.float64,'r',shape=labels.shape)
    checks = 0; offset = 0; mass = np.zeros(3)
    for rows in old.base.batches(exp.DATA/'train.jsonl',size=10000):
        ys = np.array([r['pattern_class'] for r in rows])
        assert np.array_equal(ys,labels[offset:offset+len(rows)])
        expected = np.array([expected_weights[key] if (key:=exp.cell(r)) else 1. for r in rows])
        assert np.array_equal(sw[offset:offset+len(rows)],expected)
        mass += np.bincount(ys,weights=expected,minlength=3)
        if offset%100000==0:
            r = rows[0]
            direct=v.transform([r['text']],profile=profiles[folds.fold(r['group_id'])])
            diff=original[offset]-direct
            assert not diff.nnz or np.max(np.abs(diff.data))<1e-12
            checks += 1
        offset += len(rows)
    assert np.allclose(mass,[counts[c] for c in range(3)],rtol=1e-10)
    assert exp.sha(out/'combination_weights.bin') == exp.read(out/'prepare_complete.json')['weight_sha256']
    del original,labels,sw
    print('COMBINATION VERIFICATION PASS',len(cells),checks,flush=True)

    diag = out/'diagnostic'; complete = exp.read(diag/'complete.json')
    part = exp.read(diag/'partition.json')
    assert partition_hash[1].hexdigest() == part['train_file_sha256'] == exp.sha(diag/'train.jsonl')
    assert partition_hash[0].hexdigest() == part['held_file_sha256'] == exp.sha(diag/'held.jsonl')
    assert complete['training_rows'] == partition_counts[1]
    model_bundle = joblib.load(diag/'model.joblib')
    dv, dm = model_bundle['vectorizer'], model_bundle['classifier']
    assert exp.sha(diag/'model.joblib') == complete['model_sha256']
    bank = set(); df, tf, n = Counter(), Counter(), 0
    sizes = [Counter(), Counter(), Counter()]
    for rows in old.base.batches(diag/'train.jsonl'):
        bank.update(exp.surname_key(r['aug_surname']) for r in rows if 'aug_surname' in r)
        c = CountVectorizer(**old.base.PARAMS, dtype=np.int32)
        x = c.fit_transform([old.base.normalize(r['text']) for r in rows])
        terms = c.get_feature_names_out()
        docs = np.bincount(x.indices, minlength=len(terms)); freqs = np.asarray(x.sum(axis=0)).ravel()
        df.update({str(t):int(q) for t,q in zip(terms,docs)})
        tf.update({str(t):int(q) for t,q in zip(terms,freqs)})
        n += len(rows)
    assert bank == dv.surnames
    expected_v = old.base.vectorizer_from_stats(df,tf,n)
    actual_v = dv.base_vectorizer.base_vectorizer
    assert expected_v.vocabulary_ == actual_v.vocabulary_
    assert np.array_equal(expected_v.idf_, actual_v.idf_)
    del df,tf,expected_v,x
    for rows in old.base.batches(diag/'train.jsonl'):
        for r in rows:
            item = donor(r,bank)
            if item: sizes[item[0]][item[2]] += 1
    stats = {f:empty_counts() for f in [1,2]}
    for rows in old.base.batches(diag/'train.jsonl'):
        for r in rows:
            item = donor(r,bank)
            if item:
                kind,tokens,key = item; f = folds.fold(r['group_id'])
                assert f != 0
                add_counts(stats[f],kind,tokens,1/sizes[kind][key])
    expected = CharacterProfiles.from_counts([stats[1][i]+stats[2][i] for i in range(4)])
    assert np.array_equal(expected.log_probs,dv.profiles.log_probs)
    oof = joblib.load(diag/'oof_profiles.joblib')
    for f in [1,2]:
        assert np.array_equal(CharacterProfiles.from_counts(stats[3-f]).log_probs,oof[f].log_probs)
    del stats,sizes,expected
    raw = np.memmap(diag/'oof_raw.bin',np.float64,'r',shape=(n,6))
    scale = np.maximum(np.sqrt(np.maximum((raw*raw).mean(axis=0)-raw.mean(axis=0)**2,0)),.05)
    assert np.allclose(dv.scale,scale,rtol=1e-9,atol=1e-10)
    meta = exp.read(diag/'cache/matrix.json'); cache = diag/'cache'
    dx = csr_matrix((np.memmap(cache/'data.bin',np.float64,'r',shape=(meta['nnz'],)),
                    np.memmap(cache/'indices.bin',np.int32,'r',shape=(meta['nnz'],)),
                    np.memmap(cache/'indptr.bin',np.int32,'r',shape=(n+1,))),shape=(n,meta['features']),copy=False)
    offset = 0; diag_checks = 0
    for rows in old.base.batches(diag/'train.jsonl',size=10000):
        if offset%100000 == 0:
            r = rows[0]; f = folds.fold(r['group_id'])
            direct = dv.transform([r['text']],profile=oof[f]); diff = dx[offset]-direct
            assert not diff.nnz or np.max(np.abs(diff.data))<1e-12
            assert np.array_equal(raw[offset],oof[f].features([r['text']],bank)[0])
            diag_checks += 1
        offset += len(rows)
    assert offset == n
    del raw,dx
    probes = exp.read(diag/'probe_predictions.json')
    assert exp.sha(diag/'probes.json') == complete['probe_sha256']
    pred = dm.predict(dv.transform([r['text'] for r in probes]))
    assert np.array_equal(pred,[r['predicted_class'] for r in probes])
    for r in probes:
        assert exp.normalized(r['text']) not in diagnostic_names
        assert r['korean_component'] in diagnostic_korean
        assert (r['given'] in diag_words) == (r['component_status'] == 'seen')
        assert given_map[r['given']]['fold'] == 0 if r['component_status']=='unseen' else given_map[r['given']]['fold'] != 0
    assert exp.read(diag/'probe_errors.json') == [r for r in probes if r['predicted_class']!=2]
    for status in ['seen','unseen']:
        subset=[r for r in probes if r['component_status']==status]
        predcounts=Counter(r['predicted_class'] for r in subset)
        s=complete['probes'][status]
        assert len(subset)==s['rows'] and predcounts[1]==s['2->1'] and predcounts[0]==s['2->0']
        assert predcounts[2]/len(subset)==s['recall_mixed']
    cm=np.zeros((3,3),dtype=np.int64); saved_errors=[]; parity=[]
    with (diag/'held_predictions.jsonl').open(encoding='utf-8') as stream:
        for j,line in enumerate(stream):
            r=json.loads(line); assert folds.fold(r['group_id'])==0
            assert exp.normalized(r['text']) not in diagnostic_names
            cm[r['pattern_class'],r['predicted_class']]+=1
            if r['pattern_class']!=r['predicted_class']:saved_errors.append(r)
            if j%10000==0:parity.append(r)
    assert cm.tolist()==complete['held']['confusion_matrix']
    assert saved_errors==exp.read(diag/'held_errors.json')
    assert np.array_equal(dm.predict(dv.transform([r['text'] for r in parity])),[r['predicted_class'] for r in parity])
    print('DIAGNOSTIC VERIFICATION PASS',n,diag_checks,flush=True)

    modes=frozen['candidates']; result={}
    for mode in modes:
        folder=out/mode; val=exp.read(folder/'validation.json'); fit=exp.read(folder/'fit_complete.json')
        assert exp.sha(folder/'model.joblib')==fit['model_sha256']
        bundle=joblib.load(folder/'model.joblib'); model=bundle['classifier']
        weights=exp.class_weights([counts[c] for c in range(3)],val['multiplier'])
        assert model.get_params()['class_weight']==weights
        assert np.allclose(val['sample_weight_mass'],[counts[c] for c in range(3)])
        assert np.allclose(val['effective_class_mass'],[counts[c]*weights[c] for c in range(3)])
        assert not val['convergence_warning']
        assert model.get_params()['C']==1 and model.get_params()['dual'] is False
        # Recalculate validation from serialized models; selection must remain validation-only.
        ys,ps=[],[]
        for rows in old.base.batches(exp.DATA/'validation.jsonl',size=20000):
            ys.extend(r['pattern_class'] for r in rows)
            ps.extend(model.predict(bundle['vectorizer'].transform([r['text'] for r in rows])).tolist())
        measured=old.base.metric(np.array(ys),np.array(ps))
        assert measured['confusion_matrix']==val['confusion_matrix'] and measured['macro_f1']==val['macro_f1']
        cm=np.zeros((3,3),dtype=np.int64); errors=[]; corrected=[]; regressed=[]; records=[]
        real_errors=region_errors=0
        with exp.COMMON.open(encoding='utf-8') as source,(folder/'common_predictions.jsonl').open(encoding='utf-8') as predictions:
            for j,(a,b,ref) in enumerate(zip_longest(source,predictions,reference)):
                assert a is not None and b is not None and ref is not None
                r,p=json.loads(a),json.loads(b)
                assert all(p[k]==value for k,value in r.items()) and p['test_line']==j+1
                truth,pp=r['pattern_class'],p['predicted_class']; cm[truth,pp]+=1
                if pp!=truth:
                    errors.append(p);real_errors+=not r['is_synthetic'];region_errors+=r.get('country') in {'CN','HK','TW','MO'}
                changed={**p,'reference_prediction':ref['predicted_class']}
                if ref['predicted_class']!=truth and pp==truth:corrected.append(changed)
                if ref['predicted_class']==truth and pp!=truth:regressed.append(changed)
                if j%1000==0:records.append(p)
        common=exp.read(folder/'common_metrics.json')
        assert cm.tolist()==common['all']['confusion_matrix'] and len(errors)==common['error_count']
        assert sorted(errors,key=lambda r:r['margin_gap'],reverse=True)==exp.read(folder/'common_errors.json')
        assert {'corrected':corrected,'regressed':regressed}==exp.read(folder/'common_changes_vs_reference.json')
        assert np.array_equal(model.predict(bundle['vectorizer'].transform([r['text'] for r in records])),[r['predicted_class'] for r in records])
        assert (out/'selection_frozen.json').stat().st_mtime < (folder/'common_predictions.jsonl').stat().st_mtime
        result[mode]={'rows':int(cm.sum()),'corrected':len(corrected),'regressed':len(regressed),
                      '2->1':int(cm[2,1]),'2->0':int(cm[2,0]),'mixed_false_positive':int(cm[:2,2].sum()),
                      'real_errors':real_errors,'region_errors':region_errors,'checks':'pass'}
        print('MODEL VERIFICATION PASS',mode,result[mode],flush=True)
    scores=frozen['validation']; selected=max(scores,key=lambda m:scores[m]['macro_f1'])
    assert selected==frozen['selected_variant']
    assert comparison['selection']==frozen
    style_common = {}
    for mode in ['reference',*modes]:
        totals = Counter(); wrong = Counter(); to1 = Counter(); to0 = Counter()
        for line in (out/mode/'common_predictions.jsonl').open(encoding='utf-8'):
            r=json.loads(line); key=exp.cell(r)
            if key:
                style=key[1]; totals[style]+=1; wrong[style]+=r['predicted_class']!=2
                to1[style]+=r['predicted_class']==1; to0[style]+=r['predicted_class']==0
        style_common[mode]={s:{'rows':totals[s],'errors':wrong[s],'2->1':to1[s],'2->0':to0[s]} for s in exp.STYLES}
    exp.save(out/'combination_distribution.json',{'train_A2':{s:{'original_rows':style_before[s],
        'balanced_weight_mass':style_after[s],'original_share':style_before[s]/sum(style_before.values()),
        'balanced_share':style_after[s]/sum(style_after.values())} for s in exp.STYLES},
        'common_A2':style_common,'timing':'post-selection explanatory analysis; no model changes'})
    exp.save(out/'verification.json',{'source_hashes':'pass','baseline_hashes':'pass',
        'augmentation':{'rejected_rows':len(generated),'used_for_training':False,'overlap_audit':overlap_audit,'checks':'pass'},
        'combination_balancing':{'cells':len(cells),'original_OOF_cache_checks':checks,'sample_weight_mass':mass.tolist(),'checks':'pass'},
        'diagnostic':{'train_rows':n,'cache_checks':diag_checks,'DF_IDF_profile_recount':'pass',
                      'partition_recount':'pass','probe_isolation':'pass','checks':'pass'},
        'models':result,'validation_reprediction':'pass','selection':'pass','selected_variant':selected})
    print('FINAL VERIFICATION PASS',selected,flush=True)


if __name__=='__main__':main()
