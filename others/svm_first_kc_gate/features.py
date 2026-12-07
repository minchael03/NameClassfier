"""Gate only the first-body K-C column; preserve all other role/style features."""
import numpy as np
from others.svm_kr3_roles.features import normalized, surname_key


def first_candidate(texts, surnames):
    result = []
    for text in texts:
        words = normalized(text).split()
        result.append(len(words) > 1 and surname_key(words[0]) in surnames)
    return np.asarray(result, dtype=bool)


def blocked_positions(indices, indptr, active, column):
    """CSR offsets of this column in rows whose first-surname hypothesis is off."""
    positions = np.flatnonzero(indices == column)
    rows = np.searchsorted(indptr, positions, side='right') - 1
    return positions[~active[rows]]


class FirstKCGatedVectorizer:
    def __init__(self, base):
        if base.mode != 'both' or base.selected != list(range(6)):
            raise ValueError('Expected the existing six-column role/style vectorizer')
        self.base = base
        self.surnames = base.surnames

    def transform(self, texts, profile=None):
        texts = list(texts)
        active = first_candidate(texts, self.surnames)
        x = self.base.transform(texts, profile=profile)
        positions = blocked_positions(x.indices, x.indptr, active, x.shape[1]-6)
        x.data[positions] = 0.
        # Keep explicit zeros: the source layout and all other column values stay intact.
        return x


def self_check():
    from scipy.sparse import csr_matrix
    names = ['Kim Minsoo', 'Minsoo Kim', 'Lee Kim', 'John Smith', 'Kim', ' KIM  Minsoo ', 'K. Lee']
    expected = [True, False, True, False, False, True, False]
    assert first_candidate(names, {'kim', 'lee'}).tolist() == expected

    class Toy:
        mode, selected, surnames = 'both', list(range(6)), {'kim', 'lee'}
        def transform(self, texts, profile=None):
            return csr_matrix(np.arange(1, len(texts)*8+1, dtype=float).reshape(-1, 8))

    base = Toy()
    original = base.transform(names)
    changed = FirstKCGatedVectorizer(base).transform(names)
    target = original.toarray()
    target[~np.array(expected), 2] = 0.
    assert np.array_equal(changed.toarray(), target)
    assert np.array_equal(changed.indices, original.indices)
    assert np.array_equal(changed.indptr, original.indptr)
    assert np.array_equal(base.transform(names).toarray(), original.toarray())
    empty = csr_matrix((3, 8))
    assert not len(blocked_positions(empty.indices, empty.indptr, np.zeros(3, bool), 2))
    try: FirstKCGatedVectorizer(base).transform([' '])
    except ValueError: pass
    else: raise AssertionError('Blank name accepted')
    try: FirstKCGatedVectorizer(type('Bad', (), {'mode': 'kc', 'selected': [0,1]})())
    except ValueError: pass
    else: raise AssertionError('Wrong feature layout accepted')
    print('SELF CHECK PASS: gate, both endpoints, singleton, initials, case, one-column scope, layout, blank rejection', flush=True)


if __name__ == '__main__': self_check()
