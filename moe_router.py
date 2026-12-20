"""Sparse Mixture of Experts runtime. The trained gate picks one CPU ONNX expert.
ORION is the alternative branch for uncertain gates, never a second pass after
an expert abstains. No GPU allocation or executable model serialization.
"""
import base64,json,struct,math,os,time
from pathlib import Path
from functools import lru_cache
import router

ROOT=Path(__file__).resolve().parent
MOE=ROOT/'training/moe'
@lru_cache(maxsize=1)
def config():
    try:
        d=json.loads((MOE/'inference.json').read_text(encoding='utf-8'))
        g=json.loads((MOE/'gate.json').read_text(encoding='utf-8'))
        if g['dimension']!=router.DIM or len(g['groups'])!=4:return None
        raw=base64.b64decode(g['weights'],validate=True)
        if len(raw)!=2*g['dimension']*len(g['groups']):return None
        weights=struct.unpack('<'+'h'*(len(raw)//2),raw)
        return d,g,weights
    except (OSError,ValueError,TypeError,KeyError):return None

def gate(text):
    loaded=config()
    if loaded is None:return None,0.
    _,g,w=loaded
    x=router.features(text,g['dimension'])
    if not x:return None,0.
    logits=[bias+sum(w[j*g['dimension']+i]*g['scale']*v for i,v in x.items()) for j,bias in enumerate(g['bias'])]
    m=max(logits);z=[math.exp(v-m) for v in logits];k=max(range(len(z)),key=lambda i:z[i])
    return g['groups'][k],z[k]/sum(z)

@lru_cache(maxsize=1)
def tokenizer():
    try:
        from tokenizers import Tokenizer
        t=Tokenizer.from_file(str(MOE/'tokenizer.json'))
        t.enable_truncation(max_length=config()[0]['max_len'])
        return t
    except Exception:return None

# Only loaded on demand, CPU only. Retained after first use to avoid reload latency.
@lru_cache(maxsize=4)
def session(group):
    try:
        import numpy as np
        import onnxruntime as ort
        if group not in config()[0]['groups']:return None
        so=ort.SessionOptions();so.intra_op_num_threads=2;so.inter_op_num_threads=1
        s=ort.InferenceSession(str(MOE/(group+'.int8.onnx')),sess_options=so,providers=['CPUExecutionProvider'])
        proto=np.load(MOE/(group+'.prototypes.npy'),allow_pickle=False)
        if proto.shape!=(len(config()[0]['labels']),768):return None
        return s,proto
    except Exception:return None

def rank(text,group):
    loaded=config()
    if loaded is None:return []
    d,_,_=loaded;t=tokenizer();s=session(group)
    if t is None or s is None:return []
    try:
        import numpy as np
        seq=t.encode(text[:3000])
        z,h=s[0].run(['logits','embedding'],{'input_ids':np.array([seq.ids],dtype=np.int64),'attention_mask':np.array([seq.attention_mask],dtype=np.int64)})
        def p(v):
            e=np.exp(v-np.max(v));return e/e.sum()
        probs=d['head_weight']*p(z[0])+(1-d['head_weight'])*p(d['prototype_scale']*(s[1]@h[0]))
        if not np.all(np.isfinite(probs)):return []
        return sorted(zip(d['labels'],map(float,probs)),key=lambda x:-x[1])
    except Exception:return []

def try_route(text):
    """Return None if not selected; (label or None, route) if expert attempted.
    A deliberate abstention is final: no second ONNX inference.
    """
    if os.getenv('HELIOS_DISABLE_MOE')=='1':return None
    loaded=config()
    if loaded is None:return None
    d,_,_=loaded
    if not d.get('enabled'):return None
    group,confidence=gate(text)
    if group not in d['groups'] or confidence<d['gate_threshold']:return None
    r=rank(text,group)
    # Runtime failure can fall back to ORION (no successful expert inference).
    if not r:return None
    y,p=r[0]
    if y=='other' or p<d['threshold'] or p-r[1][1]<d['margin']:return None,'moe-abstain'
    return y,'moe-'+group

def status():
    if os.getenv('HELIOS_DISABLE_MOE')=='1':return 'désactivé'
    loaded=config()
    if loaded is None:return 'fichiers absents'
    d,_,_=loaded
    if not d.get('enabled'):return 'non retenu par la calibration'
    try:
        from importlib.util import find_spec
        if any(find_spec(x) is None for x in ('onnxruntime','tokenizers')):return 'dépendances optionnelles absentes'
    except Exception:return 'indisponible'
    if any(not (MOE/(g+'.int8.onnx')).is_file() for g in d['groups']):return 'poids manquants'
    return 'actif (CPU, top-1)'
