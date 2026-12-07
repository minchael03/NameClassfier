"""Small linguistic-name-list benchmark; never trains on personal identity scores.

Run: .venv/Scripts/python.exe name_pattern_smoke.py --input PATH
Public corpus: https://download.pytorch.org/tutorial/data.zip
Labels denote membership in linguistic surname lists, not a person's nationality.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import time
import unicodedata
import zipfile

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline


def normalize(name):
    return ' '.join(unicodedata.normalize('NFKC', name).casefold().split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    args = parser.parse_args()
    assert normalize('  AbC\tDEF ') == 'abc def'
    out = Path('outputs')
    out.mkdir(exist_ok=True)
    lists = defaultdict(set)
    raw_counts = Counter()
    with zipfile.ZipFile('work/names.zip') as archive:
        for member in archive.namelist():
            if not member.startswith('data/names/') or not member.endswith('.txt'):
                continue
            language = Path(member).stem
            for name in archive.read(member).decode('utf-8-sig').splitlines():
                key = normalize(name)
                if key:
                    lists[key].add(language)
                    raw_counts[language] += 1
    assert 'Korean' in raw_counts
    # Ambiguous membership across the binary boundary has no unique gold label.
    ambiguous = {n for n, langs in lists.items() if 'Korean' in langs and len(langs) > 1}
    names = np.array(sorted(set(lists) - ambiguous))
    labels = np.array([int('Korean' in lists[n]) for n in names])
    assert len(set(names)) == len(names) and labels.sum() >= 5
    predictions = np.zeros(len(names), dtype=int)
    folds = []
    started = time.perf_counter()
    for train, test in StratifiedKFold(5, shuffle=True, random_state=42).split(names, labels):
        assert not set(names[train]) & set(names[test])
        model = make_pipeline(
            TfidfVectorizer(analyzer='char', ngram_range=(2, 4), lowercase=False),
            LogisticRegression(class_weight='balanced', C=1.0, max_iter=1000, solver='liblinear'),
        )
        model.fit(names[train], labels[train])
        predictions[test] = model.predict(names[test])
        folds.append({'test_rows': len(test), 'test_positive': int(labels[test].sum()),
                      'iterations': int(model[-1].n_iter_.max())})
    seconds = time.perf_counter() - started
    assert all(f['iterations'] < 1000 for f in folds)
    target_names = ['other_language_list', 'korean_language_list']
    report = {
        'task': 'Linguistic surname-list classification, NOT personal nationality/ethnicity',
        'source': 'https://download.pytorch.org/tutorial/data.zip',
        'sklearn_version': sklearn.__version__,
        'raw_language_counts': dict(raw_counts),
        'excluded_ambiguous_names': len(ambiguous),
        'unique_benchmark_names': len(names), 'positive_names': int(labels.sum()),
        'evaluation': '5-fold out-of-fold, normalized names unique, TF-IDF fitted inside each fold',
        'model': 'character TF-IDF 2-4 grams + balanced logistic regression, C=1, threshold=0.5',
        'classification_report': classification_report(labels, predictions, target_names=target_names, output_dict=True, zero_division=0),
        'majority_baseline': classification_report(labels, np.zeros_like(labels), target_names=target_names, output_dict=True, zero_division=0),
        'confusion_matrix_true_rows_predicted_columns': confusion_matrix(labels, predictions).tolist(),
        'folds': folds, 'train_predict_seconds': seconds,
    }
    # Read only name fields: the supplied LLM identity scores are deliberately unused.
    with args.input.open(encoding='utf-8-sig') as stream:
        rows = json.load(stream)
    user_names = [r['name'] for r in rows if isinstance(r.get('name'), str) and r['name'].strip()]
    keys = sorted({normalize(n) for n in user_names})
    lengths = [len(n) for n in user_names]
    report['user_data_profile'] = {
        'rows': len(rows), 'valid_names': len(user_names), 'normalized_unique': len(keys),
        'initials': sum(bool(re.search(r'\b[A-Za-z]\.', n)) for n in user_names),
        'multi_token': sum(len(n.split()) > 1 for n in user_names),
        'median_length': float(np.median(lengths)),
        'p95_length': float(np.percentile(lengths, 95)),
        'scores_used': False, 'predictions_on_people_generated': False,
    }
    # Uniform, blinded review sample; no identity scores or model labels attached.
    sample = random.Random(42).sample(keys, min(200, len(keys)))
    review = {'instructions': 'Annotate the spelling/language origin of the NAME only, using linguistic evidence. Do not infer the person\'s identity. Use unknown when evidence is absent. This uniform sample is for reviewing data suitability, not sufficient gold evaluation.',
              'items': [{'name': n, 'linguistic_pattern': None, 'evidence': None} for n in sample]}
    (out / 'review_sample.json').write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'smoke_results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
