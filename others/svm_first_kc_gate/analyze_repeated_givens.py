"""Post-hoc attribution only: no model fitting or benchmark-driven selection."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
from others.svm_kr3_roles.features import normalized, surname_key
from others.svm_style_profiles.features import NAMES, roman_word

OUT = ROOT / 'outputs/svm_first_kc_gate_20261207/given_analysis'
HARD = ['autumn', 'pilar', 'keri', 'reina']


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    return hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    paths = {
        'reference': ROOT/'outputs/svm_cost_diversity_20261206/cost200/model.joblib',
        'gated': ROOT/'outputs/svm_first_kc_gate_20261207/gated/model.joblib',
        'coverage': ROOT/'outputs/svm_cost_diversity_20261206/common_component_coverage.json',
        'common': ROOT/'outputs/svm_first_kc_gate_20261207/reference/common_predictions.jsonl',
    }
    hashes = {k: sha(p) for k, p in paths.items()}
    models = {k: joblib.load(paths[k]) for k in ['reference', 'gated']}
    coverage = read(paths['coverage'])['given']
    rows = [json.loads(s) for s in paths['common'].read_text(encoding='utf-8').splitlines()]
    mixed = [r for r in rows if r['pattern_class'] == 2 and r.get('aug_given')]
    givens = sorted({r['aug_given'] for r in mixed})
    surnames = sorted({surname_key(r['aug_surname']) for r in mixed})
    ref = models['reference']['vectorizer']
    role = ref.base_vectorizer
    vocab = role.base_vectorizer.get_feature_names_out()
    k = len(vocab)
    blocks = [('global_char', 0, k), ('position_hash', k, k+32768),
              ('first_body_char', k+32768, 2*k+32768),
              ('last_body_char', 2*k+32768, 3*k+32768),
              ('role_flags', 3*k+32768, 3*k+32772)]
    blocks += [(name, 3*k+32772+i, 3*k+32773+i) for i, name in enumerate(NAMES)]
    labels = [b[0] for b in blocks] + ['intercept']
    assert blocks[-1][2] == models['reference']['classifier'].n_features_in_

    def evaluate(texts, key):
        model = models[key]
        x = model['vectorizer'].transform(texts)
        clf = model['classifier']
        score = clf.decision_function(x)
        w = clf.coef_[1] - clf.coef_[2]
        pieces = [np.asarray(x[:, lo:hi] @ w[lo:hi]).ravel() for _, lo, hi in blocks]
        pieces.append(np.full(len(texts), clf.intercept_[1]-clf.intercept_[2]))
        parts = np.column_stack(pieces)
        assert np.allclose(parts.sum(axis=1), score[:, 1]-score[:, 2], atol=1e-10)
        return x, score, parts

    print('common attribution', flush=True)
    texts = [r['text'] for r in mixed]
    actual = {}
    for key in models:
        x, score, parts = evaluate(texts, key)
        pred = np.argmax(score, axis=1)
        if key == 'reference':
            assert pred.tolist() == [r['predicted_class'] for r in mixed]
        actual[key] = {'parts': parts, 'score': score, 'pred': pred}

    # Existing common rows with an identical suffix, same template, same front-role flag.
    # This holds middle/surname strings fixed. TF-IDF length normalization still changes.
    controls = defaultdict(list)
    for i, r in enumerate(mixed):
        words = normalized(r['text']).split()
        g = r['aug_given']
        if words[0] == g and g not in HARD and surname_key(words[0]) not in role.surnames:
            controls[(tuple(words[1:]), r['aug_style'])].append(i)
    paired = {}
    for g in HARD:
        pairs = []
        for i, r in enumerate(mixed):
            words = normalized(r['text']).split()
            if r['aug_given'] != g or words[0] != g:
                continue
            ids = controls.get((tuple(words[1:]), r['aug_style']), [])
            if ids:
                delta = actual['reference']['parts'][i] - actual['reference']['parts'][ids].mean(axis=0)
                pairs.append({'text': r['text'], 'control_rows': len(ids),
                              'control_given_types': len({mixed[j]['aug_given'] for j in ids}),
                              'target_prediction': int(actual['reference']['pred'][i]),
                              'control_2to1_rate': float(np.mean(actual['reference']['pred'][ids] == 1)),
                              'gap_delta_by_block': dict(zip(labels, delta.tolist()))})
        paired[g] = {'matched_target_rows': len(pairs), 'rows': pairs,
                     'mean_gap_delta_by_block': {n: float(np.mean([p['gap_delta_by_block'][n] for p in pairs])) for n in labels}}

    print('same-surname two-token grid', len(givens)*len(surnames), flush=True)
    grid_text = [f'{g} {s}' for g in givens for s in surnames]
    grid = {}
    grid_values = {}
    for key in models:
        x, scores, parts = evaluate(grid_text, key)
        grid_values[key] = (scores.reshape(len(givens), len(surnames), 3),
                            parts.reshape(len(givens), len(surnames), -1))
        grid[key] = {}
        for i, g in enumerate(givens):
            sc, pp = grid_values[key][0][i], grid_values[key][1][i]
            grid[key][g] = {'predictions': dict(Counter(str(p) for p in np.argmax(sc, axis=1))),
                            'mean_scores_0_1_2': sc.mean(axis=0).tolist(),
                            'mean_gap_1_minus_2': float((sc[:, 1]-sc[:, 2]).mean()),
                            'mean_gap_by_block': dict(zip(labels, pp.mean(axis=0).tolist()))}

    details = {}
    analyzer = role.base_vectorizer.build_analyzer()
    # Deterministic illustrative context, not chosen for a particular prediction.
    context = 'kim'
    for g in HARD + ['alana', 'angus']:
        if g not in givens:
            continue
        x, score, parts = evaluate([f'{g} {context}'], 'reference')
        coefficients = models['reference']['classifier'].coef_
        ranked = {}
        for name, lo, hi in [blocks[0], blocks[3]]:
            row = x[0, lo:hi]
            values = row.data * (coefficients[1, lo:hi]-coefficients[2, lo:hi])[row.indices]
            recs = [{'gram': str(vocab[j]), 'value': float(v),
                     'weight_1_minus_2': float(coefficients[1, lo+j]-coefficients[2, lo+j]),
                     'contribution_1_minus_2': float(c)}
                    for j, v, c in zip(row.indices, row.data, values)]
            ranked[name] = {'toward_1': sorted(recs, key=lambda r: -r['contribution_1_minus_2'])[:12],
                            'toward_2': sorted(recs, key=lambda r: r['contribution_1_minus_2'])[:12]}
        prof = ref.profiles.score(roman_word(g))
        # Split hashed position contribution into its input keys; hash collisions
        # retain shared coefficients, so these are key contributions, not semantic proof.
        words = [g, context]
        pos = {'token_count': len(words)/6, 'initial_fraction': 0.}
        for where, word in [('first', words[0]), ('last', words[-1])]:
            for n in (2, 3, 4):
                if len(word) >= n:
                    pos[f'{where}_prefix{n}={word[:n]}'] = 1.
                    pos[f'{where}_suffix{n}={word[-n:]}'] = 1.
        rawpos = role.hasher.transform([pos])
        factor = np.sqrt(x[0, k:k+32768].power(2).sum()) / np.sqrt(rawpos.power(2).sum())
        position_keys = []
        for name, value in pos.items():
            cell = role.hasher.transform([{name: value}])
            contribution = (cell @ (coefficients[1, k:k+32768]-coefficients[2, k:k+32768])).item() * factor
            position_keys.append({'key': name, 'contribution_1_minus_2': contribution})
        assert np.isclose(sum(r['contribution_1_minus_2'] for r in position_keys), parts[0, 1])
        grams = set(analyzer(g))
        actual_ids = [i for i, r in enumerate(mixed) if r['aug_given'] == g]
        details[g] = {'train_coverage_prior_audit': coverage[g],
                      'word_log_likelihood_K_C_W': list(prof),
                      'W_minus_maxKC': prof[2]-max(prof[0], prof[1]),
                      'K_minus_C': prof[0]-prof[1],
                      'vocabulary_gram_coverage': {'all': len(grams), 'retained': len(grams & set(vocab))},
                      'common_n': len(actual_ids),
                      'common_predictions': {m: dict(Counter(str(p) for p in actual[m]['pred'][actual_ids])) for m in models},
                      'common_by_style': {style: dict(Counter(str(actual['reference']['pred'][i]) for i in actual_ids if mixed[i]['aug_style']==style))
                                          for style in sorted({mixed[i]['aug_style'] for i in actual_ids})},
                      'common_mean_gap_blocks': {m: dict(zip(labels, actual[m]['parts'][actual_ids].mean(axis=0).tolist())) for m in models},
                      'example': {'text': f'{g} {context}', 'scores': score[0].tolist(),
                                  'gap_blocks': dict(zip(labels, parts[0].tolist())), 'top_grams': ranked,
                                  'position_keys': sorted(position_keys, key=lambda r:-r['contribution_1_minus_2'])}}

    # Name-level controls, excluding the four investigated names and front-surname candidates.
    groups = {'other_all': [g for g in givens if g not in HARD and surname_key(g) not in role.surnames]}
    groups['other_W_donor_zero'] = [g for g in groups['other_all'] if coverage[g]['W_profile_donor_rows']==0]
    groups['other_W_donor_seen'] = [g for g in groups['other_all'] if coverage[g]['W_profile_donor_rows']>0]
    comparisons = {}
    for group, gs in groups.items():
        ids = [givens.index(g) for g in gs]
        profiles = [ref.profiles.score(roman_word(g)) for g in gs]
        comparisons[group] = {'names': gs, 'n_names': len(gs),
            'mean_word_K_minus_C': float(np.mean([s[0]-s[1] for s in profiles])),
            'mean_word_W_minus_maxKC': float(np.mean([s[2]-max(s[0],s[1]) for s in profiles])),
            'reference_grid_mean_gap_by_block': dict(zip(labels,grid_values['reference'][1][ids].mean(axis=(0,1)).tolist())),
            'reference_grid_2to1_rate': float(np.mean(np.argmax(grid_values['reference'][0][ids],axis=2)==1)),
            'common_predictions': dict(Counter(str(actual['reference']['pred'][i]) for i,r in enumerate(mixed) if r['aug_given'] in gs))}
    for g in HARD:
        ids = [givens.index(t) for t in groups['other_all']]
        gi = givens.index(g)
        for m in models:
            # Each surname receives equal weight for every given. No model fitting.
            delta = grid_values[m][1][gi] - grid_values[m][1][ids].mean(axis=0)
            grid[m][g]['delta_vs_other_given_same_surnames'] = dict(zip(labels,delta.mean(axis=0).tolist()))

    out = {'scope': 'posthoc explanation, no fit, no selection, no new independent test',
           'input_sha256': hashes, 'gap_sign': 'positive means score1 > score2, not a probability',
           'blocks': [{'name':n,'start':lo,'end_exclusive':hi} for n,lo,hi in blocks],
           'grid': {'description':'all 175 common A2 givens x all 144 common surname keys; lowercase two-token strings; diagnostic counterfactual, not additional gold test',
                    'surnames':surnames,'results':grid},
           'details': details,'actual_same_suffix_matches':paired,'control_groups':comparisons,
           'limits':['Position features are hashed and may collide.',
                     'Shared character grams are not uniquely attributable to one token; exact score decomposition is descriptive.',
                     'Same surname string does not freeze its numeric TF-IDF value because normalization depends on the given.',
                     'W donors are weak class2 role labels, not an external Western dictionary.',
                     'Common names and errors informed this analysis; there is no new blind validation.']}
    assert {k: sha(p) for k,p in paths.items()} == hashes
    (OUT/'analysis.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print('PASS: all score sums, reference predictions, input hashes unchanged', flush=True)
    print(OUT/'analysis.json', flush=True)
    training_support(coverage, role.surnames)
    position_collision_audit()
    add_sequence_diagnostics()


def training_support(coverage, bank):
    # Read-only counts of the actual last-body role training contexts.
    terms = ['aut', 'tu', 'autu', 'utum', 'tumn', ' pi', 'ar ', 'pila', 'ilar',
             'i ', 'ri ', 'keri', 'rein', 'eina', 'lana', 'alan', ' al']
    stats = {t: {'rows_by_class': [0, 0, 0], 'examples_by_class': [[], [], []]} for t in terms}
    seen = {g: [0, 0, 0] for g in HARD}
    path = ROOT/'data/names-v004-kr3/train.jsonl'
    before = sha(path)
    n = 0
    with path.open(encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            r = json.loads(line)
            words = normalized(r['text']).split()
            y = r['pattern_class']
            # Match prior token audit after Roman normalization, not substring count.
            if any(g in r['text'].casefold() for g in HARD):
                tokens = {roman_word(w) for w in words}
                for g in tokens.intersection(HARD):
                    seen[g][y] += 1
            if len(words)>1 and surname_key(words[-1]) in bank:
                body = ' ' + ' '.join(words[:-1]) + ' '
                for t in terms:
                    if t in body:
                        stats[t]['rows_by_class'][y] += 1
                        if len(stats[t]['examples_by_class'][y])<3:
                            stats[t]['examples_by_class'][y].append(r['text'])
            if n % 1000000 == 0:
                print('train role gram audit', n, flush=True)
    assert n == 3883091 and all(seen[g]==coverage[g]['word_rows_by_class'] for g in HARD)
    assert sha(path) == before
    result = {'scope': 'read-only train rows, last surname-candidate body; raw occurrence counts, not independent samples',
              'train_sha256': before, 'rows': n, 'hard_word_rows_by_class_recount': seen,
              'last_body_role_grams': stats}
    (OUT/'training_support.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('PASS: original train hash and four name coverage counts', flush=True)


def position_collision_audit():
    model = joblib.load(ROOT/'outputs/svm_cost_diversity_20261206/cost200/model.joblib')
    role = model['vectorizer'].base_vectorizer
    hasher = role.hasher
    targets = ['first_suffix4=ilar', 'first_prefix2=pi', 'first_prefix3=pil',
               'first_suffix2=ar', 'first_prefix2=ke', 'first_suffix2=ri',
               'first_prefix3=aut', 'first_suffix4=tumn', 'first_prefix3=rei', 'first_suffix3=ina']
    target_hashes = {t: int(hasher.transform([{t:1.}]).indices[0]) for t in targets}
    counts = [Counter(), Counter(), Counter()]
    path = ROOT/'data/names-v004-kr3/train.jsonl'
    before = sha(path)
    with path.open(encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            r = json.loads(line)
            words = normalized(r['text']).split()
            keys = ['token_count']
            if any(len(''.join(c for c in w if c.isalnum() or c=='_'))==1 for w in words):
                keys.append('initial_fraction')
            for where, word in [('first',words[0]), ('last',words[-1])]:
                for length in (2,3,4):
                    if len(word)>=length:
                        keys += [f'{where}_prefix{length}={word[:length]}',
                                 f'{where}_suffix{length}={word[-length:]}']
            counts[r['pattern_class']].update(keys)
            if n%1000000==0:
                print('train position collision audit',n,flush=True)
    names = sorted(set().union(*(set(c) for c in counts)))
    hashed = hasher.transform([{t:1.} for t in names])
    assert all(np.diff(hashed.indptr)==1)
    aliases = defaultdict(list)
    for key, col in zip(names, hashed.indices):
        if int(col) in target_hashes.values():
            aliases[int(col)].append({'key':key, 'train_rows_by_class':[c[key] for c in counts]})
    k = len(role.base_vectorizer.vocabulary_)
    coef = model['classifier'].coef_
    result = {t:{'hash':col, 'coefficient_0_1_2':coef[:,k+col].tolist(),
                 'aliases_observed_train':sorted(aliases[col], key=lambda r:-sum(r['train_rows_by_class']))}
              for t,col in target_hashes.items()}
    assert n==3883091 and sha(path)==before
    (OUT/'position_collisions.json').write_text(json.dumps({'train_sha256':before,'rows':n,
        'scope':'all observed train position input keys, alternate_sign=False; alias counts are correlated rows',
        'targets':result},ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASS: all train position keys hashed and source hash unchanged',flush=True)


def add_sequence_diagnostics():
    from others.svm_style_profiles.features import ALPHABET, indices
    path = OUT/'analysis.json'
    data = read(path)
    model_path = ROOT/'outputs/svm_cost_diversity_20261206/cost200/model.joblib'
    assert sha(model_path)==data['input_sha256']['reference']
    profiles = joblib.load(model_path)['vectorizer'].profiles
    for g, info in data['details'].items():
        terms = []
        for j in indices(g):
            gram = ''.join(ALPHABET[(int(j)//len(ALPHABET)**n)%len(ALPHABET)] for n in [3,2,1,0])
            logs = profiles.log_probs[:,j]
            terms.append({'context_and_character':gram, 'log_probability_K_C_W':logs.tolist(),
                          'K_minus_C':float(logs[0]-logs[1])})
        assert np.isclose(np.mean([t['K_minus_C'] for t in terms]), info['K_minus_C'],atol=1e-6)
        info['K_minus_C_sequence_terms'] = terms
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASS: sequence log-ratios reconstruct word K-C values',flush=True)


if __name__ == '__main__':
    main()
