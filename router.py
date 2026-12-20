"""Trained routing classifier, inference using only Python stdlib.
Weights are data, never deserialized executable objects.
"""
from pathlib import Path
import base64, hashlib, json, math, re, struct, unicodedata
from collections import Counter
from functools import lru_cache

ROOT=Path(__file__).resolve().parent
DIM=4096
def features(text,dim=DIM):
    s=''.join(c for c in unicodedata.normalize('NFKD',text.lower()[:2000]) if not unicodedata.combining(c))
    words=re.findall(r'[a-z0-9]+',s)
    f=Counter()
    for w in words:
        f['w:'+w]+=2
        if len(w)>=4:
            for i in range(len(w)-2):f['c:'+w[i:i+3]]+=0.5
    for a,b in zip(words,words[1:]):f['b:'+a+' '+b]+=1
    v=Counter()
    for k,n in f.items():
        h=int.from_bytes(hashlib.blake2b(k.encode(),digest_size=8).digest(),'little')
        v[h%dim]+=n
    length=math.sqrt(sum(n*n for n in v.values())) or 1
    return {i:n/length for i,n in v.items()}

@lru_cache(maxsize=1)
def model():
    p=ROOT/'training'/'router_weights.json'
    if not p.exists():return None
    d=json.loads(p.read_text(encoding='utf-8'))
    dim=d['dimension']; labels=d['labels']; scale=d['scale']
    if dim!=DIM or not 1<=len(labels)<=64 or not 0<scale<1e3:return None
    raw=base64.b64decode(d['weights'],validate=True)
    if len(raw)!=2*dim*len(labels):return None
    weights=struct.unpack('<'+'h'*(dim*len(labels)),raw)
    return d,weights

def rank(text):
    loaded=model()
    if loaded is None:return []
    d,weights=loaded
    v=features(text,d['dimension'])
    if not v:return []
    logits=[bias+sum(weights[j*d['dimension']+i]*d['scale']*n for i,n in v.items()) for j,bias in enumerate(d['bias'])]
    mx=max(logits); e=[math.exp(x-mx) for x in logits]; z=sum(e)
    return sorted(zip(d['labels'],[x/z for x in e]),key=lambda x:-x[1])

def fallback(text):
    ranked=rank(text)
    if not ranked or len(ranked)<2:return None
    d,_=model()
    best,p=ranked[0]
    if best=='other' or p<d['threshold'] or p-ranked[1][1]<d['margin']:return None
    return best
