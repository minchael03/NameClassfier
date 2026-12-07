"""Train-only character profiles and additive numeric features for the frozen role SVM."""
from functools import lru_cache
import re
import unicodedata

import numpy as np
from scipy.sparse import csr_matrix,hstack
from others.svm_kr3_roles.features import normalized,surname_key

ALPHABET="abcdefghijklmnopqrstuvwxyz-'^$"
A=len(ALPHABET)
BOS=ALPHABET.index('^');EOS=ALPHABET.index('$')
CHAR={c:i for i,c in enumerate(ALPHABET)}
NAMES=['first_body_K_minus_C','last_body_K_minus_C','last_body_W_max',
       'last_body_W_mean','last_body_K_max','last_body_C_max']
C_REGIONS={'CN','HK','TW','MO'}
INDICES={'kc':[0,1],'mixed':[2,3,4,5],'both':list(range(6))}


def roman_word(word):
    word=unicodedata.normalize('NFKD',word.casefold())
    chunks=re.findall('[a-z]+',word)
    if '.' in word and chunks and all(len(s)==1 for s in chunks):return ''
    result=''.join(c for c in word if c in CHAR and c not in '^$').strip("-'")
    return result if sum('a'<=c<='z' for c in result)>=2 else ''


@lru_cache(maxsize=100000)
def indices(word):
    history=BOS*(A*A+A+1);result=[]
    for code in [CHAR[c] for c in word]+[EOS]:
        full=history*A+code;result.append(full);history=full%(A**3)
    return np.array(result,dtype=np.int32)


def donor(row,bank):
    words=normalized(row['text']).split();label=row['pattern_class']
    if label==2:
        token=roman_word(words[0]) if len(words)==2 else ''
        return (2,(token,),token) if token else None
    if label==1:kind=0
    elif (label==0 and row.get('country') in C_REGIONS
          and row.get('class_basis')=='F0_foreign_source'):kind=1
    else:return None
    first=len(words)>1 and surname_key(words[0]) in bank
    last=len(words)>1 and surname_key(words[-1]) in bank
    body=words[1:] if first and not last else words[:-1] if last and not first else words
    tokens=tuple(t for w in body if (t:=roman_word(w)))
    return (kind,tokens,row['group_id']) if tokens else None


class CharacterProfiles:
    def __init__(self,log_probs):self.log_probs=log_probs

    @classmethod
    def from_counts(cls,counts):
        tables=[]
        for language in range(3):
            c=counts[0][language];p=(c+.5)/(c.sum()+.5*A)
            for order in range(2,5):
                c=counts[order-1][language].reshape(-1,A)
                backoff=np.tile(p,A).reshape(c.shape)
                p=((c+5*backoff)/(c.sum(axis=1,keepdims=True)+5)).ravel()
            tables.append(np.log(p).astype(np.float32))
        return cls(np.stack(tables))

    @lru_cache(maxsize=100000)
    def score(self,word):
        ix=indices(word)
        return tuple(float(x) for x in self.log_probs[:,ix].mean(axis=1))

    def features(self,texts,bank):
        result=np.zeros((len(texts),6),dtype=np.float64)
        for i,text in enumerate(texts):
            words=normalized(text).split();scores=[]
            for word in words:
                token=roman_word(word)
                scores.append((self.score(token),len(token)+1) if token else None)
            first=scores[1:] if len(words)>1 else scores
            last=scores[:-1] if len(words)>1 else scores
            for column,body in enumerate([first,last]):
                weight=sum(t[1] for t in body if t)
                if weight:
                    result[i,column]=sum((t[0][0]-t[0][1])*t[1] for t in body if t)/weight
            if len(words)>1 and surname_key(words[-1]) in bank:
                values=[t[0] for t in last if t]
                if values:
                    w=[v[2]-max(v[0],v[1]) for v in values]
                    result[i,2:]=[max(w),sum(w)/len(w),
                        max(v[0]-max(v[1],v[2]) for v in values),
                        max(v[1]-max(v[0],v[2]) for v in values)]
        assert np.isfinite(result).all()
        return result


def scale_features(raw,scale):
    # Fixed before validation/test: retain zeros, clip extremes, preserve the original role vector.
    return np.clip(raw/scale,-5,5)*.25


class StyleVectorizer:
    def __init__(self,base_vectorizer,profiles,scale,mode):
        self.base_vectorizer=base_vectorizer;self.profiles=profiles;self.scale=scale;self.mode=mode
        self.selected=INDICES[mode];self.surnames=base_vectorizer.surnames

    def transform(self,texts,profile=None):
        texts=list(texts);base=self.base_vectorizer.transform(texts)
        raw=(profile or self.profiles).features(texts,self.surnames)
        extra=scale_features(raw,self.scale)[:,self.selected]
        return hstack([base,csr_matrix(extra)],format='csr')


def empty_counts():return [np.zeros((3,A**n),dtype=np.float64) for n in range(1,5)]


def add_counts(counts,kind,tokens,weight):
    for token in tokens:
        ix=indices(token)
        for n,c in enumerate(counts,1):np.add.at(c[kind],ix%(A**n),weight)


def self_check():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from others.svm_kr3_roles.features import RoleVectorizer
    folds=[empty_counts() for _ in range(3)]
    for f in range(3):
        for k,word in enumerate(['minsoo','xiaoming','daniel']):add_counts(folds[f],k,[word],1)
    held=CharacterProfiles.from_counts([folds[1][n]+folds[2][n] for n in range(4)])
    before=held.log_probs.copy();add_counts(folds[0],2,['zzz'],100)
    after=CharacterProfiles.from_counts([folds[1][n]+folds[2][n] for n in range(4)])
    assert np.array_equal(before,after.log_probs),'Held-out fold affected its own profile'
    full=CharacterProfiles.from_counts([sum(f[n] for f in folds) for n in range(4)])
    assert not np.array_equal(before,full.log_probs)
    names=['Kim Minsoo','Minsoo Kim','Daniel Minsoo Kim','Xiaoming Wang','Y. M. Lee']
    raw=held.features(names,{'kim','lee'})
    assert raw[0,0]==raw[1,1] and np.all(raw[3,2:]==0) and np.all(raw[4,1:]==0)
    assert roman_word('C.Y.')=='' and roman_word('Éun-ah')=='eun-ah'
    assert donor({'text':'Daniel Minsoo Kim','pattern_class':2},set()) is None
    assert donor({'text':'Daniel Kim','pattern_class':2},set())==(2,('daniel',),'daniel')
    v=TfidfVectorizer(analyzer='char_wb',ngram_range=(1,4)).fit([s.lower() for s in names])
    base=RoleVectorizer(v,{'kim','lee'},'roles');size=base.transform(names).shape[1]
    for mode,selected in INDICES.items():
        wrapped=StyleVectorizer(base,held,np.ones(6),mode);x=wrapped.transform(names)
        assert x.shape==(len(names),size+len(selected))
        assert (x[:,:size]-base.transform(names)).nnz==0
        assert np.allclose(x[:,size:].toarray(),scale_features(raw,np.ones(6))[:,selected])
    try:held.features([' '],set())
    except ValueError:pass
    else:raise AssertionError('Blank input accepted')
    print('SELF CHECK PASS: OOF exclusion invariance, role hypotheses, initials, gating, additive feature subsets')


if __name__=='__main__':self_check()
