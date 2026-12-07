"""Position and candidate-role features; inference consumes only name strings."""
import re
import unicodedata

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import FeatureHasher
from sklearn.preprocessing import normalize as l2_normalize


def normalized(text):
    if not isinstance(text,str) or not text.strip():
        raise ValueError('Name must be a non-empty string')
    return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())


def surname_key(token):
    token=''.join(c for c in unicodedata.normalize('NFKD',token.casefold())
                  if not unicodedata.combining(c))
    return ''.join(c for c in token if c.isalpha())


class RoleVectorizer:
    def __init__(self,base_vectorizer,surnames=(),mode='position'):
        if mode not in ('position','roles','roles_last'):
            raise ValueError('Unknown feature mode')
        self.base_vectorizer=base_vectorizer
        self.surnames=frozenset(surnames)
        self.mode=mode
        self.hasher=FeatureHasher(n_features=32768,input_type='dict',
                                  alternate_sign=False,dtype=np.float64)
        self.role_keep=np.array([len(t)>=2 for t in base_vectorizer.get_feature_names_out()])

    def _position(self,tokens):
        result=[]
        for words in tokens:
            row={'token_count':min(len(words),6)/6,
                 'initial_fraction':sum(len(re.sub(r'\W','',w))==1 for w in words)/len(words)}
            for where,word in [('first',words[0]),('last',words[-1])]:
                for n in (2,3,4):
                    if len(word)>=n:
                        row[f'{where}_prefix{n}={word[:n]}']=1.0
                        row[f'{where}_suffix{n}={word[-n:]}']=1.0
            result.append(row)
        return l2_normalize(self.hasher.transform(result),copy=False)

    def _given(self,texts,indices,n):
        k=len(self.base_vectorizer.vocabulary_)
        if not indices:
            return csr_matrix((n,k),dtype=np.float64)
        x=self.base_vectorizer.transform(texts).astype(np.float64)
        x.data*=self.role_keep[x.indices]
        x.eliminate_zeros()
        x=l2_normalize(x,copy=False)
        sizes=np.zeros(n,dtype=np.int32)
        sizes[indices]=np.diff(x.indptr)
        ptr=np.r_[np.int32(0),np.cumsum(sizes,dtype=np.int32)]
        return csr_matrix((x.data,x.indices,ptr),shape=(n,k),copy=False)

    def parts(self,texts,base=None):
        names=[normalized(s) for s in texts]
        tokens=[s.split() for s in names]
        raw=self.base_vectorizer.transform(names) if base is None else base
        parts=[raw.astype(np.float64,copy=False),self._position(tokens)]
        if self.mode in ('roles','roles_last'):
            first_text,last_text,first_idx,last_idx=[],[],[],[]
            flags=np.zeros((len(names),4),dtype=np.float64)
            for i,words in enumerate(tokens):
                first=len(words)>1 and surname_key(words[0]) in self.surnames
                last=len(words)>1 and surname_key(words[-1]) in self.surnames
                flags[i]=[first,last,first and last,not(first or last)]
                if first and self.mode=='roles':first_idx.append(i);first_text.append(' '.join(words[1:]))
                if last:last_idx.append(i);last_text.append(' '.join(words[:-1]))
            if self.mode=='roles':
                parts.append(self._given(first_text,first_idx,len(names)))
            parts.extend([self._given(last_text,last_idx,len(names)),
                          l2_normalize(csr_matrix(flags),copy=False)])
        return parts

    def transform(self,texts):
        return l2_normalize(hstack(self.parts(texts),format='csr'),copy=False)


def self_check():
    from sklearn.feature_extraction.text import TfidfVectorizer
    v=TfidfVectorizer(analyzer='char_wb',ngram_range=(1,4),lowercase=False,dtype=np.float32)
    v.fit(['kim wilson','wilson kim','penelope kim','lee kim','john smith'])
    position=RoleVectorizer(v,mode='position')
    role=RoleVectorizer(v,{'kim','lee'},mode='roles')
    names=['Kim Wilson','Wilson Kim','Penelope Kim','Lee Kim','John Smith']
    raw=v.transform([normalized(s) for s in names])
    assert (raw[0]-raw[1]).nnz==0
    assert (position.transform(names)[0]-position.transform(names)[1]).nnz>0
    parts=role.parts(names)
    assert parts[2][0].nnz>0 and parts[3][0].nnz==0
    assert parts[2][1].nnz==0 and parts[3][1].nnz>0
    assert parts[2][3].nnz>0 and parts[3][3].nnz>0
    assert parts[2][4].nnz==0 and parts[3][4].nnz==0
    assert np.allclose(role.transform(names).power(2).sum(axis=1),1)
    assert np.allclose(role.transform(names).toarray(),
        l2_normalize(hstack(role.parts(names,base=raw),format='csr')).toarray())
    light=RoleVectorizer(v,{'kim','lee'},mode='roles_last')
    expected=l2_normalize(hstack([parts[0],parts[1],parts[3],parts[4]],format='csr'))
    assert light.transform(names).shape[1]==role.transform(names).shape[1]-len(v.vocabulary_)
    assert np.allclose(light.transform(names).toarray(),expected.toarray())
    assert np.allclose(light.parts(names)[-1].toarray(),parts[-1].toarray())
    try:role.transform([' '])
    except ValueError:pass
    else:raise AssertionError('Empty name accepted')
    print('SELF CHECK PASS: order distinction, both candidate directions, missing candidates, normalization, cache parity')


if __name__=='__main__':self_check()
