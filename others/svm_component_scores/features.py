"""Group-cross-fitted component margins, appended to the frozen style-role vector."""
import numpy as np
from scipy.sparse import csr_matrix, hstack
from others.svm_kr3_roles.features import normalized, surname_key
from others.svm_style_profiles.features import roman_word, scale_features

NAMES = ['component_W_margin_max', 'component_W_margin_mean']


def body_tokens(text, bank):
    words = normalized(text).split()
    if len(words) < 2 or surname_key(words[-1]) not in bank:
        return ()
    return tuple(t for word in words[:-1] if (t := roman_word(word)))


def donor(row, bank):
    words = normalized(row['text']).split()
    if len(words) < 2:
        return None
    first, last = (surname_key(words[i]) in bank for i in [0, -1])
    if row['pattern_class'] == 1 and first != last:
        body = words[1:] if first else words[:-1]
        tokens = tuple(t for word in body if (t := roman_word(word)))
        return (0, tokens) if tokens else None
    if row['pattern_class'] == 2 and len(words) == 2 and last and not first:
        token = roman_word(words[0])
        return (1, (token,)) if token else None
    return None


def training_tokens(corpus, excluded=None):
    sets = [set(), set()]
    for fold, pair in enumerate(corpus):
        if fold != excluded:
            for label in [0, 1]:
                sets[label].update(pair[label])
    ambiguous = sets[0] & sets[1]
    return [sorted(s - ambiguous) for s in sets], sorted(ambiguous)


class ComponentScorer:
    def __init__(self, vectorizer, classifier):
        self.vectorizer, self.classifier = vectorizer, classifier

    def margins(self, tokens):
        if not tokens:
            return np.empty(0, dtype=np.float64)
        return self.classifier.decision_function(self.vectorizer.transform(tokens))

    def features(self, texts, bank):
        parts = [body_tokens(text, bank) for text in texts]
        unique = sorted({t for tokens in parts for t in tokens})
        scores = dict(zip(unique, self.margins(unique)))
        result = np.zeros((len(parts), 2), dtype=np.float64)
        for i, tokens in enumerate(parts):
            if tokens:
                values = [scores[t] for t in tokens]
                result[i] = [max(values), np.mean(values)]
        assert np.isfinite(result).all()
        return result


class ComponentVectorizer:
    def __init__(self, base, auxiliary, scale):
        self.base, self.auxiliary, self.scale = base, auxiliary, scale

    def transform(self, texts, auxiliary=None, profile=None):
        texts = list(texts)
        original = self.base.transform(texts, profile=profile)
        raw = (auxiliary or self.auxiliary).features(texts, self.base.surnames)
        return hstack([original, csr_matrix(scale_features(raw, self.scale))], format='csr')


def self_check():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    bank = {'kim', 'lee'}
    assert donor({'text': 'Kim Minsoo', 'pattern_class': 1}, bank) == (0, ('minsoo',))
    assert donor({'text': 'Minsoo Kim', 'pattern_class': 1}, bank) == (0, ('minsoo',))
    assert donor({'text': 'Daniel Kim', 'pattern_class': 2}, bank) == (1, ('daniel',))
    for text, label in [('Kim Daniel', 2), ('Daniel Minsoo Kim', 2), ('Kim Lee', 1), ('Y. M. Lee', 1)]:
        assert donor({'text': text, 'pattern_class': label}, bank) is None
    corpus = [[['minsoo', 'shared'], ['daniel']], [['jiho', 'amb'], ['alice', 'amb']], [['hyejin'], ['peter']]]
    before = training_tokens(corpus, 0)
    corpus[0][1].append('changed')
    assert training_tokens(corpus, 0) == before
    assert 'amb' not in before[0][0] + before[0][1] and before[1] == ['amb']
    tokens = ['minsoo', 'hyejin', 'jiho', 'sooyeon', 'daniel', 'alice', 'peter', 'oliver']
    v = TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 4), sublinear_tf=True).fit(tokens)
    m = LinearSVC(C=1, class_weight='balanced', dual=False).fit(v.transform(tokens), [0]*4 + [1]*4)
    scorer = ComponentScorer(v, m)
    assert np.all(scorer.margins(tokens[:4]) < 0) and np.all(scorer.margins(tokens[4:]) > 0)
    raw = scorer.features(['Daniel Kim', 'Daniel Minsoo Kim', 'Y. M. Lee', 'Daniel Smith'], bank)
    assert raw[0, 0] == raw[1, 0] and raw[1, 1] < raw[0, 1] and np.all(raw[2:] == 0)
    class Toy:
        surnames = bank
        def transform(self, texts, profile=None):
            return csr_matrix(np.ones((len(texts), 3)))
    wrapped = ComponentVectorizer(Toy(), scorer, np.ones(2))
    x = wrapped.transform(['Daniel Kim'])
    assert x.shape == (1, 5) and np.array_equal(x[:, :3].toarray(), [[1, 1, 1]])
    assert np.allclose(x[:, 3:].toarray(), scale_features(raw[:1], np.ones(2)))
    try:
        body_tokens(' ', bank)
    except ValueError:
        pass
    else:
        raise AssertionError('blank name accepted')
    print('SELF CHECK PASS: donor roles, ambiguity filtering, excluded-fold invariance, pooling, gating, prefix, blank rejection')
