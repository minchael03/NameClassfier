"""Frozen role/style SVM ablations: drop two K-C columns; exact position keys."""
import re
import numpy as np
from scipy.sparse import hstack
from sklearn.preprocessing import normalize
from others.svm_kr3_roles.features import normalized

MODES = ['no_kc', 'exact_position', 'both']


def position_dict(text):
    words = normalized(text).split()
    row = {'token_count': min(len(words), 6)/6,
           'initial_fraction': sum(len(re.sub(r'\W', '', w)) == 1 for w in words)/len(words)}
    for where, word in [('first', words[0]), ('last', words[-1])]:
        for n in (2, 3, 4):
            if len(word) >= n:
                row[f'{where}_prefix{n}={word[:n]}'] = 1.
                row[f'{where}_suffix{n}={word[-n:]}'] = 1.
    return row


class AblationVectorizer:
    def __init__(self, base, position, mode):
        if mode not in MODES or base.mode != 'both' or base.selected != list(range(6)):
            raise ValueError('Expected the frozen six-column style model and a known ablation')
        self.base, self.position, self.mode = base, position, mode
        self.k = len(base.base_vectorizer.base_vectorizer.vocabulary_)

    def adapt(self, x, texts):
        if self.mode != 'no_kc':
            # Keep every non-position value bitwise unchanged. The original block
            # norm carries its existing outer role-vector normalization weight.
            old = x[:, self.k:self.k+32768]
            gain = np.sqrt(np.asarray(old.power(2).sum(axis=1)).ravel())
            pos = normalize(self.position.transform(position_dict(t) for t in texts), copy=False)
            pos = pos.multiply(gain[:, None]).tocsr()
            x = hstack([x[:, :self.k], pos, x[:, self.k+32768:]], format='csr')
        if self.mode != 'exact_position':
            x = hstack([x[:, :-6], x[:, -4:]], format='csr')
        x.sort_indices()
        return x

    def transform(self, texts, profile=None):
        texts = list(texts)
        return self.adapt(self.base.transform(texts, profile=profile), texts)


def self_check():
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from others.svm_kr3_roles.features import RoleVectorizer
    from others.svm_style_profiles.features import CharacterProfiles, StyleVectorizer, empty_counts
    names = ['Pilar Gong', 'Pilar Kim', 'Keri Lee', 'Reina Kim', 'Kim Minsoo', 'Kim', 'Y. M. Lee']
    tf = TfidfVectorizer(analyzer='char_wb', ngram_range=(1,4)).fit([normalized(t) for t in names])
    role = RoleVectorizer(tf, {'kim','lee','gong'}, 'roles')
    base = StyleVectorizer(role, CharacterProfiles.from_counts(empty_counts()), np.ones(6), 'both')
    dv = DictVectorizer().fit([position_dict(t) for t in names])
    assert dv.vocabulary_['first_suffix4=ilar'] != dv.vocabulary_['last_suffix4=gong']
    assert len(set(dv.vocabulary_.values())) == len(dv.vocabulary_)
    x = base.transform(names); k = len(tf.vocabulary_); dim = len(dv.vocabulary_)
    for mode in MODES:
        v = AblationVectorizer(base, dv if mode!='no_kc' else None, mode)
        y = v.transform(names)
        assert np.array_equal(y.toarray(), v.adapt(x, names).toarray())
        if mode == 'no_kc':
            assert np.array_equal(y.toarray(), hstack([x[:,:-6],x[:,-4:]]).toarray())
        else:
            assert np.array_equal(y[:,:k].toarray(),x[:,:k].toarray())
            old_end = -6 if mode=='both' else x.shape[1]
            new_end = -4 if mode=='both' else y.shape[1]
            assert np.array_equal(y[:,k+dim:new_end].toarray(), x[:,k+32768:old_end].toarray())
            assert np.allclose(y[:,k:k+dim].power(2).sum(axis=1),x[:,k:k+32768].power(2).sum(axis=1))
            assert np.array_equal(y[:,-4:].toarray(),x[:,-4:].toarray())
        if mode != 'no_kc':
            before = dict(dv.vocabulary_)
            v.transform(['Unobservedzzzz Kim'])
            assert dv.vocabulary_ == before
        try: v.transform([' '])
        except ValueError: pass
        else: raise AssertionError('Blank input accepted')
    print('SELF CHECK PASS: exact collision split, all modes, fixed other values/norms, unknowns, singleton, initials, blank', flush=True)


if __name__ == '__main__':
    self_check()
