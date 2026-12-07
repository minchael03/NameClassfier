"""Refit the best feature family on train component folds 1/2 only."""
from collections import Counter
import gc
import json
import time

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer
from others.svm_cost_diversity import experiment as exp
from others.svm_style_profiles.features import (CharacterProfiles, StyleVectorizer,
    add_counts, donor, empty_counts, scale_features)
from others.svm_kr3_roles.features import RoleVectorizer


def run():
    old, out = exp.old, exp.OUT/'diagnostic'
    out.mkdir(exist_ok=True)
    started = time.perf_counter()
    folds = old.FoldMap(exp.read(exp.SOURCE/'fold_components.json'))
    materials = exp.read(exp.OUT/'materials.json')
    givens = materials['givens']
    held_tokens = set(sorted((g for g,info in givens.items() if info['fold']==0),key=exp.rank)[:200])
    purged_groups = set()
    for rows in old.base.batches(exp.DATA/'train.jsonl'):
        for r in rows:
            if folds.fold(r['group_id']) != 0 and any(exp.roman_word(w) in held_tokens for w in r['text'].split()):
                purged_groups.add(r['group_id'])
    exp.save(out/'purge_design.json',{'held_tokens':sorted(held_tokens),'purged_groups':sorted(purged_groups),
             'max_held_given_types':200,'selection':'fold0 A2 given, deterministic SHA256 rank, first200',
             'reason':'component-fold exclusion alone leaves all A2 givens as tokens in unrelated foreign-source names',
             'scope':'diagnostic only; remove all variants of any source group with a held token'})
    names, words, bank = set(), set(), set()
    counts, by_fold = Counter(), Counter()
    actual_korean_pool = set(); purged_rows = 0
    with (out/'train.jsonl').open('w', encoding='utf-8') as training, (out/'held.jsonl').open('w', encoding='utf-8') as held:
        for rows in old.base.batches(exp.DATA/'train.jsonl'):
            for r in rows:
                f = folds.fold(r['group_id'])
                if f == 0:
                    held.write(json.dumps(r, ensure_ascii=False)+'\n')
                elif r['group_id'] in purged_groups:
                    purged_rows += 1
                else:
                    training.write(json.dumps(r, ensure_ascii=False)+'\n')
                    names.add(exp.normalized(r['text']))
                    words.update(t for w in r['text'].split() if (t := exp.roman_word(w)))
                    if 'aug_surname' in r: bank.add(exp.surname_key(r['aug_surname']))
                    if token := exp.middle(r): actual_korean_pool.add(token)
                    counts[r['pattern_class']] += 1; by_fold[f] += 1
    unseen = sorted(held_tokens, key=exp.rank)
    seen = sorted((g for g,info in givens.items() if info['fold'] != 0 and g in words and info['group'] not in purged_groups), key=exp.rank)[:len(unseen)]
    unseen = unseen[:len(seen)]
    assert unseen and seen and not set(unseen)&words and set(seen)<=words
    korean = sorted(actual_korean_pool)
    surnames = sorted(bank, key=lambda s: exp.rank('diagnostic-surname|'+s))[:4]
    probes, probe_names = [], set()
    for status, tokens in [('seen', seen), ('unseen', unseen)]:
        for given in tokens:
            for style_index, style in enumerate(exp.STYLES):
                for j, surname in enumerate(surnames):
                    k = korean[(style_index*4+j)%len(korean)]
                    text = exp.render(given, surname, k, style, j)
                    key = exp.normalized(text)
                    if key in names or key in probe_names: continue
                    probe_names.add(key)
                    probes.append({'text': text, 'pattern_class': 2, 'component_status': status,
                                   'given': given, 'style': style, 'surname': surname,
                                   'korean_component': k})
    exp.save(out/'probe_design.json', {'seen_givens': seen, 'unseen_givens': unseen,
             'train_Roman_word_count': len(words), 'surnames': surnames, 'K_middle_components': korean[:16],
             'rows': len(probes), 'counts': dict(Counter(r['component_status'] for r in probes)),
             'unseen_any_train_Roman_word_overlap': 0, 'probe_train_full_name_overlap': 0,
             'comparison_limit': 'synthetic all-class2 probes, weak A2 labels; seen/unseen names differ; not causal proof'})
    exp.save(out/'probes.json', probes)
    exp.save(out/'partition.json', {'training_rows': sum(counts.values()), 'class_counts': [counts[c] for c in range(3)],
             'training_rows_by_source_fold': dict(by_fold), 'held_fold': 0, 'surnames': sorted(bank),
             'token_purged_groups':len(purged_groups),'token_purged_rows':purged_rows,
             'train_file_sha256': exp.sha(out/'train.jsonl'), 'held_file_sha256': exp.sha(out/'held.jsonl')})
    print('DIAGNOSTIC PARTITION', sum(counts.values()), len(seen), len(unseen), len(probes), flush=True)

    # Every learned feature statistic is rebuilt using this subtrain only.
    df, tf = Counter(), Counter(); n = 0
    for rows in old.base.batches(out/'train.jsonl'):
        c = CountVectorizer(**old.base.PARAMS, dtype=np.int32)
        x = c.fit_transform([old.base.normalize(r['text']) for r in rows])
        terms = c.get_feature_names_out()
        docs = np.bincount(x.indices, minlength=len(terms))
        freq = np.asarray(x.sum(axis=0)).ravel()
        df.update({str(t): int(v) for t,v in zip(terms,docs)})
        tf.update({str(t): int(v) for t,v in zip(terms,freq)})
        n += len(rows)
        if n%500000 == 0: print('DIAGNOSTIC DF', n, flush=True)
    v = old.base.vectorizer_from_stats(df, tf, n)
    exp.save(out/'feature_fit.json', {'rows': n, 'features': len(v.vocabulary_),
             'chosen_df': [df[t] for t in v.get_feature_names_out()],
             'chosen_tf': [tf[t] for t in v.get_feature_names_out()],
             'fit_scope': 'internal train folds1/2 only; min_df3,max_features100000'})
    del df, tf, x; gc.collect()
    sizes = [Counter(), Counter(), Counter()]
    for rows in old.base.batches(out/'train.jsonl'):
        for r in rows:
            item = donor(r, bank)
            if item: sizes[item[0]][item[2]] += 1
    stats = {f: empty_counts() for f in [1,2]}
    donor_counts = Counter()
    for rows in old.base.batches(out/'train.jsonl'):
        for r in rows:
            item = donor(r, bank)
            if item:
                kind, tokens, key = item
                f = folds.fold(r['group_id']); assert f in [1,2]
                add_counts(stats[f], kind, tokens, 1/sizes[kind][key])
                donor_counts[f'{f}_{kind}'] += 1
    full = CharacterProfiles.from_counts([stats[1][i]+stats[2][i] for i in range(4)])
    profiles = {1: CharacterProfiles.from_counts(stats[2]), 2: CharacterProfiles.from_counts(stats[1])}
    joblib.dump(full, out/'full_profile.joblib', compress=3)
    joblib.dump(profiles, out/'oof_profiles.joblib', compress=3)
    exp.save(out/'profile_fit.json', {'donor_counts': dict(donor_counts), 'internal_train_folds': [1,2],
             'training_profile_sources': {'1': [2], '2': [1]}, 'held_fold0_used': False})
    del stats, sizes; gc.collect()
    raw = np.memmap(out/'oof_raw.bin', dtype=np.float64, mode='w+', shape=(n,6))
    total, squares, offset = np.zeros(6), np.zeros(6), 0
    for rows in old.base.batches(out/'train.jsonl', size=10000):
        f = np.array([folds.fold(r['group_id']) for r in rows])
        a = np.zeros((len(rows),6))
        for fold in [1,2]:
            ids = np.flatnonzero(f == fold)
            if len(ids): a[ids] = profiles[fold].features([rows[j]['text'] for j in ids], bank)
        raw[offset:offset+len(rows)] = a
        total += a.sum(axis=0); squares += (a*a).sum(axis=0); offset += len(rows)
        if offset%500000 == 0: print('DIAGNOSTIC OOF', offset, flush=True)
    assert offset == n; raw.flush()
    scale = np.maximum(np.sqrt(np.maximum(squares/n-(total/n)**2, 0)), .05)
    exp.save(out/'scaling.json', {'std': scale.tolist(), 'mean': (total/n).tolist(), 'scope': 'internal OOF train only'})
    role = RoleVectorizer(v, bank, 'roles')
    wrapper = StyleVectorizer(role, full, scale, 'both')
    cache = out/'cache'; cache.mkdir(exist_ok=True)
    nnz = offset = 0; checks = []
    with (cache/'data.bin').open('wb') as fd, (cache/'indices.bin').open('wb') as fi, (cache/'indptr.bin').open('wb') as fp, (cache/'labels.bin').open('wb') as fy:
        np.array([0], np.int32).tofile(fp)
        for rows in old.base.batches(out/'train.jsonl', size=10000):
            x = hstack([role.transform([r['text'] for r in rows]),
                        csr_matrix(scale_features(raw[offset:offset+len(rows)], scale))], format='csr')
            if offset%500000 == 0:
                expected = wrapper.transform([rows[0]['text']], profile=profiles[folds.fold(rows[0]['group_id'])])
                diff = x[0]-expected
                assert not diff.nnz or np.max(np.abs(diff.data)) < 1e-12
                checks.append({'row': offset, 'direct_cache_parity': 'pass'})
                print('DIAGNOSTIC CSR', offset, flush=True)
            x.data.tofile(fd); x.indices.astype(np.int32).tofile(fi)
            (x.indptr[1:].astype(np.int64)+nnz).astype(np.int32).tofile(fp)
            np.array([r['pattern_class'] for r in rows], np.int8).tofile(fy)
            nnz += x.nnz; offset += len(rows)
            assert nnz < np.iinfo(np.int32).max
    features = x.shape[1]; del x, raw; gc.collect()
    exp.save(cache/'matrix.json', {'rows': n, 'features': features, 'nnz': nnz, 'checks': checks})
    x = csr_matrix((np.memmap(cache/'data.bin', np.float64, 'r', shape=(nnz,)),
                    np.memmap(cache/'indices.bin', np.int32, 'r', shape=(nnz,)),
                    np.memmap(cache/'indptr.bin', np.int32, 'r', shape=(n+1,))), shape=(n,features), copy=False)
    y = np.memmap(cache/'labels.bin', np.int8, 'r', shape=(n,))
    print('DIAGNOSTIC FIT START', x.shape, flush=True)
    model, seconds = exp.fit_model(x, y, exp.class_weights([counts[c] for c in range(3)], 1))
    del x, y; gc.collect()
    joblib.dump({'vectorizer': wrapper, 'classifier': model}, out/'model.joblib', compress=3)
    truth, predictions, errors, excluded, held_rows = [], [], [], 0, 0
    with (out/'held_predictions.jsonl').open('w', encoding='utf-8') as stream:
        for rows in old.base.batches(out/'held.jsonl', size=10000):
            held_rows += len(rows)
            filtered = [r for r in rows if exp.normalized(r['text']) not in names]
            excluded += len(rows)-len(filtered)
            if not filtered: continue
            scores = model.decision_function(wrapper.transform([r['text'] for r in filtered]))
            pred = model.classes_[scores.argmax(axis=1)]
            for r, pp, mm in zip(filtered, pred, scores):
                record = {**r, 'predicted_class': int(pp), 'svm_margins': mm.tolist()}
                stream.write(json.dumps(record, ensure_ascii=False)+'\n')
                truth.append(r['pattern_class']); predictions.append(int(pp))
                if pp != r['pattern_class']: errors.append(record)
    exp.save(out/'held_errors.json', errors)
    held_metrics = old.base.metric(np.array(truth), np.array(predictions))
    scores = model.decision_function(wrapper.transform([r['text'] for r in probes]))
    pred = model.classes_[scores.argmax(axis=1)]
    probe_predictions = [{**r, 'predicted_class': int(pp), 'svm_margins': mm.tolist()}
                         for r,pp,mm in zip(probes,pred,scores)]
    exp.save(out/'probe_predictions.json', probe_predictions)
    exp.save(out/'probe_errors.json', [r for r in probe_predictions if r['predicted_class'] != 2])
    summary = {}
    for status in ['seen','unseen']:
        subset = [r for r in probe_predictions if r['component_status'] == status]
        cm = Counter(r['predicted_class'] for r in subset)
        summary[status] = {'rows': len(subset), 'given_types': len({r['given'] for r in subset}),
                           'recall_mixed': cm[2]/len(subset), '2->0': cm[0], '2->1': cm[1],
                           'by_style': {s: {'rows': sum(r['style']==s for r in subset),
                            'correct': sum(r['style']==s and r['predicted_class']==2 for r in subset)} for s in exp.STYLES}}
    exp.save(out/'complete.json', {'fit_seconds': seconds, 'iterations': int(model.n_iter_),
             'convergence_warning': False, 'total_seconds': time.perf_counter()-started,
             'training_rows': n, 'features': features, 'held_before_name_exclusion': held_rows,
             'held_train_name_overlap_excluded': excluded, 'held': held_metrics, 'probes': summary,
             'model_sha256': exp.sha(out/'model.joblib'), 'probe_sha256': exp.sha(out/'probes.json')})
    print('DIAGNOSTIC COMPLETE', json.dumps(summary), flush=True)
