"""Export the selected checkpoint, calibrate the policy on dev, and only then
measure the ONNX int8 router on held-out prompts."""
from pathlib import Path
import argparse, json, statistics, time, os, hashlib
import torch
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from transformers import AutoTokenizer
from safetensors.torch import load_file
import train_encoder as tr
import quality, router
from functools import lru_cache
from torch import nn

class ExportOutput(nn.Module):
    def __init__(self,model):
        super().__init__();self.model=model
    def forward(self,input_ids,attention_mask):
        pooled=self.model.pool(input_ids,attention_mask)
        return self.model.head(pooled),nn.functional.normalize(pooled,dim=-1)

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def probs(x):
    z=x-x.max();e=np.exp(z);return e/e.sum()
@lru_cache(maxsize=2048)
def route_legacy(q):
    ids=tuple(c['id'] for c in quality.lexical_retrieve(q))
    return ids, router.fallback(q) if not ids else None

def eval_policy(rows,ranked,threshold,margin,mode,priority='deep-first'):
    result=[]
    for (y,q),r in zip(rows,ranked):
        ids,linear=route_legacy(q)
        ids=list(ids)
        lexical=ids[:]
        pred=r[0][0] if r else None
        p=r[0][1] if r else 0
        diff=p-r[1][1] if len(r)>1 else 0
        deep=pred if pred!='other' and p>=threshold and diff>=margin else None
        if mode=='nova' and not ids and linear: ids=[linear]
        if mode=='orion' and not ids:
            if priority=='nova-first' and linear:ids=[linear]
            elif deep:ids=[deep]
            elif linear:ids=[linear]
        ok=(not ids if y=='other' else y in ids)
        wrong=bool(ids and (y=='other' or y not in ids))
        result.append(dict(prompt=q,expected=y,lexical=lexical,linear=linear,deep_top1=pred,deep_score=p,selected=ids,correct=ok,wrong=wrong))
    return dict(correct=sum(x['correct'] for x in result),wrong=sum(x['wrong'] for x in result),count=len(result),missed=sum(not x['selected'] and x['expected']!='other' for x in result),cases=result)

def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('--base',required=True)
    pa.add_argument('--encoder-dir',default=str(tr.TRAIN/'encoder'))
    a=pa.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    out=Path(a.encoder_dir)
    meta=json.loads((out/'train_report.json').read_text())
    labels=meta['labels']; length=meta['max_len']
    tok=AutoTokenizer.from_pretrained(a.base,local_files_only=True,use_fast=True)
    model=tr.RouterEncoder(a.base,len(labels))
    state=load_file(str(out/'best_trainable.safetensors'))
    missing,unexpected=model.load_state_dict(state,strict=False)
    assert not unexpected and all(n.startswith(('encoder.embeddings.','encoder.encoder.layer.0.')) for n in missing)
    model.eval()
    example=tok('Expliquer les enregistrements SRV du domaine.',return_tensors='pt')
    fp=out/'router.fp32.onnx'
    print('EXPORT FP32',flush=True)
    with torch.no_grad():
        torch.onnx.export(ExportOutput(model),(example['input_ids'],example['attention_mask']),str(fp),input_names=['input_ids','attention_mask'],output_names=['logits','embedding'],dynamic_axes={'input_ids':{0:'batch',1:'seq'},'attention_mask':{0:'batch',1:'seq'},'logits':{0:'batch'},'embedding':{0:'batch'}},opset_version=17,dynamo=False)
    print('QUANTIZE',flush=True)
    quantize_dynamic(str(fp),str(out/'router.int8.onnx'),weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul','Gather'],per_channel=True)
    opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
    s=ort.InferenceSession(str(out/'router.int8.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
    def encode_rows(rows,batch=10):
        logits=[]; embeddings=[];ms=[]
        for j in range(0,len(rows),batch):
            inp=tok([q for _,q in rows[j:j+batch]],truncation=True,max_length=length,padding=True,return_tensors='np')
            start=time.perf_counter()
            z,h=s.run(['logits','embedding'],{k:inp[k].astype(np.int64) for k in ('input_ids','attention_mask')})
            ms.append((time.perf_counter()-start)*1000/len(z))
            logits.extend(z);embeddings.extend(h)
        return np.asarray(logits),np.asarray(embeddings),ms
    def make_rank(z,h,protos,alpha,scale):
        ranks=[]
        for a,b in zip(z,h):
            p=alpha*probs(a)+(1-alpha)*probs(scale*(protos@b))
            ranks.append(sorted(zip(labels,map(float,p)),key=lambda x:-x[1]))
        return ranks
    train,dev,test=tr.load_rows()
    # Train-derived prototypes: do not use dev/test embeddings for fitting the centroids.
    print('BUILD PROTOTYPES',flush=True)
    _,train_h,_=encode_rows(train)
    protos=np.stack([train_h[[y==k for y,_ in train]].mean(axis=0) for k in labels])
    protos=protos/np.maximum(np.linalg.norm(protos,axis=1,keepdims=True),1e-8)
    np.save(out/'prototypes.npy',protos.astype(np.float32),allow_pickle=False)
    print('CALIBRATE DEV',flush=True)
    dev_z,dev_h,dev_ms=encode_rows(dev)
    choices=[]
    for alpha in (0.,0.25,0.5,0.75,1.):
      for scale in (20.,40.,70.):
        pred_dev=make_rank(dev_z,dev_h,protos,alpha,scale)
        for t in (0.08,0.12,0.16,0.20,0.25,0.30,0.35,0.40,0.50,0.60,0.75,0.99):
            for m in (0.01,0.025,0.04,0.08,0.12,0.2):
                for priority in ('deep-first','nova-first'):
                    r=eval_policy(dev,pred_dev,t,m,'orion',priority)
                    choices.append((r['correct']-2.5*r['wrong'], -r['wrong'],t,m,alpha,scale,priority))
    _,_,t,m,alpha,scale,priority=max(choices)
    pred_dev=make_rank(dev_z,dev_h,protos,alpha,scale)
    cfg=dict(labels=labels,max_len=length,threshold=t,margin=m,head_weight=alpha,prototype_scale=scale,priority=priority,parameter_count=meta['trainable_parameters'],base=meta['base'],quantization='ONNX dynamic int8 on MatMul/Gather')
    (out/'inference.json').write_text(json.dumps(cfg,indent=2))
    print('CALIBRATED',t,m,flush=True)
    test_z,test_h,test_ms=encode_rows(test,batch=1)
    pred_test=make_rank(test_z,test_h,protos,alpha,scale)
    field=json.loads((tr.TRAIN/'field_eval.json').read_text())
    field_rows=[(r['expected'][0] if r['expected'] else 'other',r['prompt']) for r in field]
    field_z,field_h,field_ms=encode_rows(field_rows)
    pred_field=make_rank(field_z,field_h,protos,alpha,scale)
    report={'model':cfg,'trainable':meta['trainable_parameters'],'changed':meta['changed_parameters'],'best_epoch':meta['best_epoch'],
            'test_head_top1':sum(labels[int(np.argmax(p))]==y for p,(y,_) in zip(test_z,test)),
            'test_top1':sum(r[0][0]==y for r,(y,_) in zip(pred_test,test)),'dev_top1':sum(r[0][0]==y for r,(y,_) in zip(pred_dev,dev)),
            'test_count':len(test),'dev_count':len(dev),'field_count':len(field_rows),
            'median_cpu_INFERENCE_ms':statistics.median(test_ms),'onnx_model_bytes':(out/'router.int8.onnx').stat().st_size,
            'onnx_sha256':digest(out/'router.int8.onnx')}
    for name,rows,ranked in [('dev',dev,pred_dev),('test',test,pred_test),('field',field_rows,pred_field)]:
        report[name]={mode:eval_policy(rows,ranked,t,m,mode,priority) for mode in ('lexical','nova','orion')}
    (out/'eval_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({k:({m:{kk:vv for kk,vv in r.items() if kk!='cases'} for m,r in v.items()} if k in ('dev','test','field') else v) for k,v in report.items()},ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
