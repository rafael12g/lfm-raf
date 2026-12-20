"""Optional quantized French encoder. All inference is CPU-only; prior NOVA
router remains usable when the optional packages or model are absent."""
from pathlib import Path
from functools import lru_cache
import json, os, math

ROOT=Path(__file__).resolve().parent
ENC=ROOT/'training'/'encoder'
_last_error=None
@lru_cache(maxsize=1)
def runtime():
    global _last_error
    try:
        # Keep dependencies optional and lazy. No automatic download.
        import onnxruntime as ort
        from tokenizers import Tokenizer
        d=json.loads((ENC/'inference.json').read_text(encoding='utf-8'))
        tok=Tokenizer.from_file(str(ENC/'tokenizer.json'))
        tok.enable_truncation(max_length=int(d['max_len']))
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=2
        opt.inter_op_num_threads=1
        opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session=ort.InferenceSession(str(ENC/'router.int8.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
        import numpy as np
        protos=np.load(ENC/'prototypes.npy',allow_pickle=False)
        if protos.shape!=(len(d['labels']),768):raise ValueError('prototype shape')
        _last_error=None
        return d,tok,session,protos
    except Exception as e:
        _last_error=str(e)
        return None

def rank(text):
    if os.getenv('ORION_DISABLE_ENCODER')=='1':return []
    loaded=runtime()
    if loaded is None:return []
    d,tok,session,protos=loaded
    try:
        import numpy as np
        seq=tok.encode(text[:3000])
        inputs={'input_ids':np.array([seq.ids],dtype=np.int64),'attention_mask':np.array([seq.attention_mask],dtype=np.int64)}
        logits,embedding=session.run(['logits','embedding'],inputs)
        logits=logits[0];embedding=embedding[0]
        if len(logits)!=len(d['labels']) or not all(math.isfinite(float(x)) for x in logits):return []
        def softmax(v):
            e=np.exp(v-np.max(v));return e/e.sum()
        p=d['head_weight']*softmax(logits)+(1-d['head_weight'])*softmax(d['prototype_scale']*(protos@embedding))
        if not np.all(np.isfinite(p)):return []
        return sorted(zip(d['labels'],map(float,p)),key=lambda x:-x[1])
    except Exception:return []

def pick(ranked,threshold,margin):
    if len(ranked)<2:return None
    y,p=ranked[0]
    if y=='other' or p<threshold or p-ranked[1][1]<margin:return None
    return y

def fallback(text):
    r=rank(text)
    if not r:return None
    d,_,_,_=runtime()
    return pick(r,d['threshold'],d['margin'])

def priority():
    try:return json.loads((ENC/'inference.json').read_text(encoding='utf-8')).get('priority','deep-first')
    except (OSError,ValueError):return 'deep-first'

def status():
    if os.getenv('ORION_DISABLE_ENCODER')=='1':return 'désactivé'
    try:
        from importlib.util import find_spec
        if not (ENC/'router.int8.onnx').exists():return 'poids absents'
        if find_spec('onnxruntime') is None or find_spec('tokenizers') is None:return 'dépendances optionnelles absentes'
    except Exception:return 'indisponible'
    if runtime() is None:return 'indisponible'
    return 'actif (CPU int8)'
