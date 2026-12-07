"""Train-only component probes, fixed class-cost sweep and controlled recombination."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import argparse
from collections import Counter, defaultdict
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
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC
from others.svm_style_profiles import experiment as old
from others.svm_style_profiles.features import roman_word
from others.svm_kr3_roles.features import normalized, surname_key

OUT = ROOT/'outputs/svm_cost_diversity_20261206'
SOURCE, DATA, COMMON = old.OUT, old.DATA, old.COMMON
read, save, sha = old.read, old.save, old.sha
COSTS = {'cost125': 1.25, 'cost150': 1.5, 'cost200': 2.0}
STYLES = ['given_surname', 'given_initial_surname', 'given_korean_surname', 'korean_given_surname']


def rank(value):
    return hashlib.sha256(('42|'+value).encode()).hexdigest()


def middle(row):
    """Use only middle components already labelled as A2, with explicit position parity."""
    if not row.get('aug_given') or row.get('aug_style') not in STYLES[2:]:
        return ''
    words = normalized(row['text']).split()
    given = normalized(row['aug_given'])
    if len(words) < 3 or surname_key(words[-1]) != surname_key(row['aug_surname']):
        return ''
    if row['aug_style'] == STYLES[2] and words[0] == given:
        body = words[1:-1]
    elif row['aug_style'] == STYLES[3] and words[-2] == given:
        body = words[:-2]
    else:
        return ''
    return ' '.join(body) if body and all(roman_word(w) for w in body) else ''


def render(given, surname, korean, style, index):
    initial = chr(65+int(rank(given+'|'+str(index))[:8], 16)%26)+'.'
    if style == STYLES[0]: return f'{given} {surname}'
    if style == STYLES[1]: return f'{given} {initial} {surname}'
    if style == STYLES[2]: return f'{given} {korean} {surname}'
    if style == STYLES[3]: return f'{korean} {given} {surname}'
    raise ValueError('unknown template')


def recombine(givens, bank, pools, forbidden, per_style=8):
    used = set(forbidden)
    for given, info in sorted(givens.items()):
        fold = info['fold']
        korean_pool = sorted(pools[fold])
        assert korean_pool
        surnames = sorted(bank, key=lambda s: rank(given+'|'+s))
        for style in STYLES:
            accepted = 0
            for j, surname in enumerate(surnames):
                k = int(rank(given+'|'+style+'|'+surname)[:8], 16)%len(korean_pool)
                korean = korean_pool[k]
                text = render(given, surname, korean, style, j)
                key = normalized(text)
                if key in used: continue
                used.add(key)
                yield {'text': text, 'pattern_class': 2, 'is_synthetic': True,
                       'class_basis': 'experiment_train_only_recombination',
                       'source': 'train_only_recombination', 'aug_given': given,
                       'aug_surname': surname, 'aug_style': style, 'oof_fold': fold,
                       'given_parent_group': info['group'], 'korean_component': korean,
                       'group_id': 'recombination:'+rank(given)}
                accepted += 1
                if accepted == per_style: break


def class_weights(counts, multiplier):
    weights = {c: sum(counts)/(3*int(counts[c])) for c in range(3)}
    weights[2] *= multiplier
    return weights


def cell(row):
    if row.get('class_basis') != 'A2_synthetic_western_given_korean_surname': return None
    style = row['aug_style']
    if style == 'given_SURNAME': style = 'given_surname'  # casefold makes these the same form.
    return (roman_word(row['aug_given']), style, surname_key(row['aug_surname']))


def combination_weights(cells):
    """Equal A2 mass per given, then observed style, then observed surname cell."""
    styles = defaultdict(set); surnames = defaultdict(set)
    for g,s,k in cells:
        styles[g].add(s); surnames[g,s].add(k)
    per_given = sum(cells.values())/len(styles)
    return {key: per_given/(len(styles[key[0]])*len(surnames[key[:2]])*n)
            for key,n in cells.items()}


def fit_model(x, y, weights, sample_weight=None):
    model = LinearSVC(C=1, class_weight=weights, dual=False, tol=1e-4,
                      max_iter=10000, random_state=42, verbose=1)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(x, y, sample_weight=sample_weight)
    assert not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, time.perf_counter()-start


def self_check():
    row = {'text': 'Daniel Minsoo Kim', 'aug_given': 'daniel', 'aug_surname': 'kim',
           'aug_style': STYLES[2]}
    assert middle(row) == 'minsoo'
    assert middle({**row, 'text': 'Minsoo Daniel Kim', 'aug_style': STYLES[3]}) == 'minsoo'
    assert not middle({**row, 'text': 'Unknown Minsoo Kim'})
    info = {'daniel': {'fold': 1, 'group': 'parent'}}
    rows = list(recombine(info, {'kim', 'lee', 'park'}, [set(), {'minsoo'}, set()], {'daniel kim'}, 2))
    assert len(rows) == 8 and len({r['text'] for r in rows}) == 8
    assert not any(normalized(r['text']) == 'daniel kim' for r in rows)
    assert all(r['oof_fold'] == 1 and r['text'].split()[-1] == r['aug_surname'] for r in rows)
    counts = np.array([100, 50, 10]); w = class_weights(counts, 1.5)
    assert np.allclose(np.array([w[i]*counts[i] for i in range(3)]), [160/3, 160/3, 80])
    naug = 32; scale = counts[2]/(counts[2]+naug)
    assert np.isclose((counts[2]+naug)*scale*w[2], counts[2]*w[2])
    cells = Counter({('a','plain','kim'): 4, ('a','initial','kim'): 2,
                     ('b','plain','kim'): 1, ('b','plain','lee'): 1})
    weights = combination_weights(cells)
    assert np.isclose(sum(cells[k]*weights[k] for k in cells), 8)
    assert np.isclose(sum(cells[k]*weights[k] for k in cells if k[0]=='a'), 4)
    try: render('a','b','c','bad',0)
    except ValueError: pass
    else: raise AssertionError('invalid template accepted')
    try: normalized(' ')
    except ValueError: pass
    else: raise AssertionError('blank accepted')
    print('SELF CHECK PASS: middle role, deterministic recombination, duplicate exclusion, class mass, invalid inputs', flush=True)


def prepare():
    self_check()
    v = joblib.load(SOURCE/'both/vectorizer.joblib')
    folds = old.FoldMap(read(SOURCE/'fold_components.json'))
    givens, pools, names, counts, cells = {}, [set() for _ in range(3)], set(), Counter(), Counter()
    digest = hashlib.sha256()
    with (DATA/'train.jsonl').open('rb') as stream:
        for i, line in enumerate(stream):
            digest.update(line); r = json.loads(line)
            counts[r['pattern_class']] += 1; names.add(normalized(r['text']))
            if key := cell(r): cells[key] += 1
            if r.get('class_basis') == 'A2_synthetic_western_given_korean_surname':
                given = roman_word(r['aug_given'])
                if given and given == normalized(r['aug_given']):
                    info = {'fold': folds.fold(r['group_id']), 'group': r['group_id']}
                    assert given not in givens or givens[given] == info
                    givens[given] = info
                    if token := middle(r): pools[info['fold']].add(token)
    manifest = read(DATA/'manifest.json')
    assert digest.hexdigest() == manifest['splits']['train']['sha256']
    generated = list(recombine(givens, v.surnames, pools, names))
    assert len(generated) > 0
    outnames = {normalized(r['text']) for r in generated}
    assert len(outnames) == len(generated) and not outnames & names
    # Evaluate-only files are consulted AFTER generation, as a fail-closed overlap audit.
    overlaps = {}
    for label, path in [('validation', DATA/'validation.jsonl'), ('internal_test', DATA/'test.jsonl'),
                        ('common', COMMON), ('held_variants', COMMON.parent/'held_out_variants.jsonl')]:
        same_name = same_given = 0
        for batch in old.base.batches(path):
            for r in batch:
                same_name += normalized(r['text']) in outnames
                same_given += bool(r.get('aug_given') and roman_word(r['aug_given']) in givens)
        overlaps[label] = {'generated_name_overlap': same_name, 'synthetic_given_overlap': same_given}
    save(OUT/'overlap_audit.json', overlaps)
    rejected = any(d['generated_name_overlap'] or d['synthetic_given_overlap'] for d in overlaps.values())
    assert rejected, 'Protocol v2 expects the already documented failed generation; do not change silently'
    with (OUT/'rejected_augmentation.jsonl').open('w', encoding='utf-8') as stream:
        for r in generated: stream.write(json.dumps(r, ensure_ascii=False)+'\n')
    save(OUT/'materials.json', {'givens': givens, 'korean_pools': [sorted(s) for s in pools],
         'surnames': sorted(v.surnames), 'class_counts': [counts[c] for c in range(3)]})
    save(OUT/'augmentation_audit.json', {'rows': len(generated), 'given_types': len(givens),
         'given_counts': dict(Counter(r['aug_given'] for r in generated)),
         'style_counts': dict(Counter(r['aug_style'] for r in generated)),
         'korean_pool_sizes': [len(s) for s in pools], 'train_name_overlap': 0,
         'new_W_types': 0, 'used_for_training': False, 'status': 'rejected_before_training_overlap',
         'train_sha256': digest.hexdigest(), 'rejected_sha256': sha(OUT/'rejected_augmentation.jsonl')})
    weights = combination_weights(cells)
    sw = np.memmap(OUT/'combination_weights.bin',np.float64,'w+',shape=(i+1,))
    mass = np.zeros(3); a2mass = 0.; minima = float('inf'); maxima = 0.
    for j,rline in enumerate((DATA/'train.jsonl').open(encoding='utf-8')):
        r = json.loads(rline); key = cell(r); w = weights[key] if key else 1.
        sw[j] = w; mass[r['pattern_class']] += w
        if key: a2mass += w; minima = min(minima,w); maxima = max(maxima,w)
    assert np.allclose(mass,[counts[c] for c in range(3)],rtol=1e-10)
    sw.flush()
    save(OUT/'combination_audit.json',{'A2_rows':sum(cells.values()),'cells':len(cells),
         'given_types':len(givens),'sample_weight_mass':mass.tolist(),'A2_weight_mass':a2mass,
         'A2_min_weight':minima,'A2_max_weight':maxima,'non_A2_weight':1,
         'weight_sha256':sha(OUT/'combination_weights.bin'),
         'formula':'N_A2 / (N_given * N_styles_given * N_surnames_given_style * N_rows_cell)',
         'scope':'existing train rows only; no new full names; fixed class mass; non-A2 unchanged'})
    save(OUT/'prepare_complete.json', {'rows': i+1,'weight_sha256':sha(OUT/'combination_weights.bin'),
         'generation_rejected':True,'training_new_rows':0})
    print('PREPARE COMPLETE', i+1, 'new combinations rejected; existing cells balanced',len(cells), flush=True)


def fit(mode):
    counts = np.array(read(OUT/'materials.json')['class_counts'])
    multiplier = COSTS.get(mode, 1.0)
    if mode == 'combined': multiplier = read(OUT/'cost_selection.json')['multiplier']
    x, y, meta = old.load_cache('both')
    sw = None
    if mode in ('diversity', 'combined'):
        sw = np.memmap(OUT/'combination_weights.bin',np.float64,'r',shape=y.shape)
        mass = np.bincount(y, weights=sw, minlength=3)
        assert np.allclose(mass, counts, rtol=1e-10)
    else: mass = counts.astype(float)
    folder = OUT/mode; folder.mkdir(exist_ok=True)
    weights = class_weights(counts, multiplier)
    print('FIT START', mode, multiplier, x.shape, x.nnz, flush=True)
    model, seconds = fit_model(x, y, weights, sw)
    result = {'mode': mode, 'multiplier': multiplier, 'class_weights': weights,
              'sample_weight_mass': mass.tolist(), 'effective_class_mass': [mass[c]*weights[c] for c in range(3)],
              'fit_seconds': seconds, 'iterations': int(model.n_iter_), 'convergence_warning': False,
              'features': x.shape[1], 'train_rows': len(y), 'nnz': x.nnz}
    del x, y, sw; gc.collect()
    v = joblib.load(SOURCE/'both/vectorizer.joblib')
    ys, predictions = [], []
    for rows in old.base.batches(DATA/'validation.jsonl', size=10000):
        ys.extend(r['pattern_class'] for r in rows)
        predictions.extend(model.predict(v.transform([r['text'] for r in rows])).tolist())
    result.update(old.base.metric(np.array(ys), np.array(predictions)))
    save(folder/'validation.json', result)
    joblib.dump({'vectorizer': v, 'classifier': model, 'config': result, 'classes': [0,1,2]}, folder/'model.joblib', compress=3)
    save(folder/'fit_complete.json', {'model_sha256': sha(folder/'model.joblib')})
    print('FIT COMPLETE', mode, result['macro_f1'], seconds, flush=True)


def evaluate(mode):
    assert (OUT/'selection_frozen.json').exists()
    old.previous.OUT = OUT
    old.previous.common_evaluate(joblib.load(OUT/mode/'model.joblib'), OUT/mode)
    reference = [json.loads(s) for s in (OUT/'reference/common_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    current = [json.loads(s) for s in (OUT/mode/'common_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    fixed, regressed = [], []
    for a,b in zip(reference, current, strict=True):
        assert (a['test_line'],a['text'],a['pattern_class']) == (b['test_line'],b['text'],b['pattern_class'])
        record = {**b, 'reference_prediction': a['predicted_class']}
        if a['predicted_class'] != a['pattern_class'] and b['predicted_class'] == b['pattern_class']: fixed.append(record)
        if a['predicted_class'] == a['pattern_class'] and b['predicted_class'] != b['pattern_class']: regressed.append(record)
    save(OUT/mode/'common_changes_vs_reference.json', {'corrected': fixed, 'regressed': regressed})


def child(phase, mode=None):
    command = [sys.executable, '-u', str(Path(__file__).resolve()), '--phase', phase]
    if mode: command += ['--model', mode]
    path = OUT/'logs'/f'{phase}_{mode or "shared"}.log'; path.parent.mkdir(exist_ok=True)
    with path.open('w', encoding='utf-8') as log:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf-8', errors='replace')
        for line in proc.stdout: log.write(line); log.flush(); print(line, end='', flush=True)
        code = proc.wait()
    if code: raise RuntimeError(f'{phase} {mode}: exit {code}; {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['prepare','diagnostic','fit','evaluate'])
    parser.add_argument('--model', choices=[*COSTS,'diversity','combined'])
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check: self_check(); return
    OUT.mkdir(parents=True, exist_ok=True)
    if args.phase:
        if args.phase == 'prepare': prepare()
        elif args.phase == 'diagnostic':
            from others.svm_cost_diversity.diagnostic import run
            run()
        elif args.phase == 'fit': fit(args.model)
        else: evaluate(args.model)
        return
    start = time.perf_counter()
    protocol = {'date': '2026-12-06', 'dataset_manifest': read(DATA/'manifest.json'),
                'baseline': str(SOURCE/'both'), 'costs': COSTS,
                'protocol_version':3,
                'augmentation': 'new combinations rejected before training due to overlap; existing A2 given/style/surname cells balanced instead',
                'mass_control': 'original balanced weights; A2 hierarchical cell weights preserve total A2 and class2 mass; non-A2 sample weight=1',
                'diagnostic': 'exclude connected component fold0; additionally purge source groups containing first200 SHA-ranked fold0 A2 givens anywhere; refit all features; seen/unseen train-only probes',
                'selection': 'validation macro F1; ties baseline,cost,diversity,combined then smaller cost',
                'test_evaluation': 'all predeclared candidates after selection freeze; test never reselects',
                'test_history': 'previously inspected fixed common benchmark, not blind',
                'external_dictionary': False, 'memory_monitoring': False, 'source_modified': False}
    if (OUT/'protocol.json').exists() and 'protocol_version' not in read(OUT/'protocol.json'):
        assert not any((OUT/m/'fit_complete.json').exists() for m in [*COSTS,'diversity','combined'])
        shutil.copyfile(OUT/'protocol.json',OUT/'protocol_v1_rejected.json')
        save(OUT/'protocol_amendment.json',{'reason':'fixed recombination generator collided with evaluation names; no candidate trained yet',
             'counts':read(OUT/'overlap_audit.json'),'new_method':'existing-train hierarchical combination balancing; no new names',
             'test_rows_used_to_choose_or_filter_training_names':False,'before_any_new_validation':True})
        save(OUT/'protocol.json',protocol)
    if (OUT/'protocol.json').exists() and read(OUT/'protocol.json').get('protocol_version')==2:
        assert not any((OUT/m/'fit_complete.json').exists() for m in [*COSTS,'diversity','combined'])
        shutil.copyfile(OUT/'protocol.json',OUT/'protocol_v2_before_token_purge.json')
        save(OUT/'diagnostic_amendment.json',{'reason':'component-fold exclusion leaves no completely unseen given tokens',
             'method':protocol['diagnostic'],'before_any_model_fit':True,'test_used_for_design':False})
        save(OUT/'protocol.json',protocol)
    if (OUT/'protocol.json').exists(): assert read(OUT/'protocol.json') == protocol
    else: save(OUT/'protocol.json', protocol)
    if not (OUT/'provenance.json').exists():
        save(OUT/'provenance.json', {key: sha(SOURCE/'both'/f'{key}.joblib') for key in ['model','vectorizer']})
    save(OUT/'environment.json', {'python': platform.python_version(), 'sklearn': sklearn.__version__,
                                 'numpy': np.__version__, 'scipy': scipy.__version__})
    ref = OUT/'reference'; ref.mkdir(exist_ok=True)
    for name in ['validation.json','common_metrics.json','common_predictions.jsonl','common_errors.json','common_verification.json']:
        if not (ref/name).exists(): shutil.copyfile(SOURCE/'both'/name, ref/name)
    if not (OUT/'prepare_complete.json').exists(): child('prepare')
    if not (OUT/'diagnostic/complete.json').exists(): child('diagnostic')
    for mode in COSTS:
        if not (OUT/mode/'fit_complete.json').exists(): child('fit', mode)
    cost_scores = {'reference': read(ref/'validation.json'), **{m: read(OUT/m/'validation.json') for m in COSTS}}
    best = max(cost_scores, key=lambda m: (cost_scores[m]['macro_f1'], -COSTS.get(m, 1)))
    choice = {'mode': best, 'multiplier': COSTS.get(best, 1), 'validation_macro_f1': cost_scores[best]['macro_f1']}
    if (OUT/'cost_selection.json').exists(): assert read(OUT/'cost_selection.json') == choice
    else: save(OUT/'cost_selection.json', choice)
    modes = [*COSTS, 'diversity'] + (['combined'] if choice['multiplier'] != 1 else [])
    for mode in modes:
        if not (OUT/mode/'fit_complete.json').exists(): child('fit', mode)
    scores = {'reference': read(ref/'validation.json'), **{m: read(OUT/m/'validation.json') for m in modes}}
    selected = max(scores, key=lambda m: scores[m]['macro_f1'])  # Ordered dict implements fixed tie preference.
    frozen = {'selected_variant': selected, 'validation': scores, 'candidates': modes,
              'test_used_for_selection': False, 'source_train_sha256': protocol['dataset_manifest']['splits']['train']['sha256']}
    if (OUT/'selection_frozen.json').exists(): assert read(OUT/'selection_frozen.json') == frozen
    else: save(OUT/'selection_frozen.json', frozen)
    print('SELECTION FROZEN', selected, flush=True)
    for mode in modes:
        if not (OUT/mode/'common_changes_vs_reference.json').exists(): child('evaluate', mode)
    save(OUT/'comparison.json', {'protocol': protocol, 'selection': frozen,
         'common': {m: read(OUT/m/'common_metrics.json') for m in ['reference', *modes]},
         'total_seconds': time.perf_counter()-start})
    print('ALL COMPLETE', selected, round(time.perf_counter()-start, 1), flush=True)


if __name__ == '__main__': main()
