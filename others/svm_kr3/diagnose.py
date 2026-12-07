"""Read-only model diagnostics: train class-2 recall and selected token exposures."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
import time

import joblib
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'others/svm'))
from train_evaluate import normalize


def main():
    started=time.perf_counter();out=ROOT/'outputs/svm_kr3'
    bundle=joblib.load(out/'model.joblib');v=bundle['vectorizer'];model=bundle['classifier']
    counts=defaultdict(Counter);rows=[];exposure=defaultdict(Counter)
    targets=['penelope','vladimir','leroy','laverne']
    def score():
        if not rows:return
        pred=model.predict(v.transform([normalize(r['text']) for r in rows]))
        for r,p in zip(rows,pred):counts[r['class_basis']][int(p)]+=1
        rows.clear()
    with (ROOT/'data/names-v004-kr3/train.jsonl').open('rb') as stream:
        for line in stream:
            is_two=b'"pattern_class":2' in line
            lower=line.lower()
            if is_two or any(t.encode() in lower for t in targets):
                r=json.loads(line)
                words=set(re.findall('[a-z]+',normalize(r['text'])))
                for word in targets:
                    if word in words:exposure[word][str(r['pattern_class'])]+=1
                if r['pattern_class']==2:
                    rows.append(r)
                    if len(rows)>=20000:score()
    score()
    total=sum(sum(c.values()) for c in counts.values())
    assert total==152154
    result={'train_class2_n':total,'train_class2_recall':sum(c[2] for c in counts.values())/total,
        'train_class2_by_rule':{k:{'n':sum(c.values()),'recall':c[2]/sum(c.values()),
            'predicted_counts':dict(c)} for k,c in counts.items()},
        'selected_given_token_train_exposures':dict(exposure),'seconds':time.perf_counter()-started}
    (out/'diagnostics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
