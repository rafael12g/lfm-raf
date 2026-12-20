"""Export four experts, fit the light gate on training data and calibrate
the deployment policy exclusively on validation. Test stays untouched.
"""
import argparse,json,time,statistics,hashlib,base64,gc
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from scipy.sparse import csr_matrix
from transformers import AutoTokenizer
from safetensors.torch import load_file
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic,QuantType
import train_encoder as tr
import train_moe,moe_config as mc,router,quality,encoder_router
from export_encoder import ExportOutput

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training/moe'
def matrix(rows):
    vals=[];cols=[];ptr=[0]
    for _,q in rows:
        for i,v in router.features(q).items():cols.append(i);vals.append(v)
        ptr.append(len(vals))
    return csr_matrix((vals,cols,ptr),shape=(len(rows),router.DIM))
def probs(z):
    v=np.exp(z-z.max(axis=-1,keepdims=True));return v/v.sum(axis=-1,keepdims=True)
def ranks(p,labels):return [sorted(zip(labels,map(float,row)),key=lambda x:-x[1]) for row in p]
def onnx_session(path):
    so=ort.SessionOptions();so.intra_op_num_threads=2;so.inter_op_num_threads=1
    return ort.InferenceSession(str(path),sess_options=so,providers=['CPUExecutionProvider'])
def get_outputs(sess,rows,tok,length,batch=10):
    zs=[];hs=[];ms=[]
    for i in range(0,len(rows),batch):
        t=tok([x[1] for x in rows[i:i+batch]],padding=True,truncation=True,max_length=length,return_tensors='np')
        now=time.perf_counter()
        z,h=sess.run(['logits','embedding'],{k:t[k].astype(np.int64) for k in ('input_ids','attention_mask')})
        ms.append((time.perf_counter()-now)*1000/len(z));zs.extend(z);hs.extend(h)
    return np.asarray(zs),np.asarray(hs),ms
def top(r,threshold,margin):
    if not r or len(r)<2 or r[0][0]=='other' or r[0][1]<threshold or r[0][1]-r[1][1]<margin:return None
    return r[0][0]
def summary(rows,selected):
    result=[]
    for (y,q),(ids,source) in zip(rows,selected):
        ok=(not ids if y=='other' else y in ids)
        wrong=bool(ids and (y=='other' or y not in ids))
        result.append(dict(prompt=q,expected=y,selected=ids,source=source,correct=ok,wrong=wrong))
    return dict(correct=sum(x['correct'] for x in result),wrong=sum(x['wrong'] for x in result),missed=sum(not x['selected'] and x['expected']!='other' for x in result),count=len(result),cases=result)
def score_rows(rows,prep,expert_ranks,t,m,g,base_on=True):
    out=[]
    for i,(_,q) in enumerate(rows):
        old_ids,old_source,group,confidence=prep[i]
        # lexical and NOVA layers have priority in the inherited system.
        if old_source in ('lexical','learned-fallback'):
            out.append((old_ids,old_source));continue
        if confidence>=g:
            pred=top(expert_ranks[group][i],t,m)
            out.append(([pred] if pred else [],'moe-'+group if pred else 'moe-abstain'))
        elif base_on:out.append((old_ids,old_source))
        else:out.append(([],'none'))
    return summary(rows,out)
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--out',default=str(OUT));a=p.parse_args()
    torch.set_num_threads(3);torch.set_num_interop_threads(1)
    out=Path(a.out);meta=json.loads((out/'train_report.json').read_text())
    labels=meta['labels'];length=meta['max_len'];groups=list(mc.GROUPS)
    assert len(meta['experts'])==4 and meta['trained_parameters']>=100_000_000
    train,dev,test=train_moe.load_moe_rows()
    fresh=[tuple(x.split('\t',1)) for x in (ROOT/'training/moe_fresh.tsv').read_text().splitlines() if x.strip()]
    existing={q.casefold().strip() for _,q in train+dev+test}
    assert not any(q.casefold().strip() in existing for _,q in fresh)
    field=json.loads((ROOT/'training/field_eval.json').read_text())
    field=[(x['expected'][0] if x['expected'] else 'other',x['prompt']) for x in field]
    blind=[tuple(x.split('\t',1)) for x in (ROOT/'training/moe_blind.tsv').read_text(encoding='utf-8').splitlines() if x.strip()]
    assert not any(q.casefold().strip() in existing for _,q in blind)
    splits={'dev':dev,'test':test,'field':field,'fresh':fresh,'blind':blind}
    tok=AutoTokenizer.from_pretrained(a.base,local_files_only=True,use_fast=True)
    # Learned cheap top-1 gate: four superclasses from 4096 hashed lexical features.
    gate=LogisticRegression(C=20,max_iter=400,random_state=20)
    gate.fit(matrix(train),[mc.LABEL_GROUP[y] for y,_ in train])
    gnames=list(gate.classes_);weights=gate.coef_;scale=float(np.max(np.abs(weights))/32760)
    quant=np.rint(weights/scale).astype('<i2')
    gate_cfg=dict(dimension=router.DIM,groups=gnames,scale=scale,bias=gate.intercept_.tolist(),weights=base64.b64encode(quant.tobytes()).decode(),parameters=int(weights.size+gate.intercept_.size))
    (out/'gate.json').write_text(json.dumps(gate_cfg,separators=(',',':')))
    all_p={};gate_stats={};prep={}
    for name,rows in splits.items():
        p=probs(matrix(rows)@(quant.astype(float)*scale).T+gate.intercept_)
        pred=[gnames[int(np.argmax(v))] for v in p]
        gate_stats[name]=dict(correct=sum(x==mc.LABEL_GROUP[y] for x,(y,_) in zip(pred,rows)),count=len(rows))
        items=[]
        for (y,q),g,pp in zip(rows,pred,p):
            lex=[c['id'] for c in quality.lexical_retrieve(q)]
            if lex:ids,src=lex,'lexical'
            elif (lin:=router.fallback(q)):ids,src=[lin],'learned-fallback'
            elif (old:=encoder_router.fallback(q)):ids,src=[old],'neural-fallback'
            else:ids,src=[],'none'
            items.append((ids,src,g,float(pp.max())))
        prep[name]=items
    print('GATE',gate_stats,flush=True)
    # Each expert has its own checkpoint and prototypes. Evaluate all expert branches
    # offline to calibrate / compare; runtime invokes at most one.
    raw={x:{} for x in splits};timings={};files={}
    for group in groups:
        print('EXPORT',group,flush=True)
        model=tr.RouterEncoder(a.base,len(labels));state=load_file(str(out/(group+'.safetensors')))
        missing,unexp=model.load_state_dict(state,strict=False)
        assert not unexp and all(n.startswith(('encoder.embeddings.','encoder.encoder.layer.0.')) for n in missing)
        model.eval();ex=tok('Diagnostic réseau local.',return_tensors='pt')
        fp=out/(group+'.fp32.onnx');onnx=out/(group+'.int8.onnx')
        with torch.no_grad():
            torch.onnx.export(ExportOutput(model),(ex['input_ids'],ex['attention_mask']),str(fp),input_names=['input_ids','attention_mask'],output_names=['logits','embedding'],dynamic_axes={'input_ids':{0:'batch',1:'seq'},'attention_mask':{0:'batch',1:'seq'},'logits':{0:'batch'},'embedding':{0:'batch'}},opset_version=17,dynamo=False)
        del model,state;gc.collect()
        quantize_dynamic(str(fp),str(onnx),weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul','Gather'],per_channel=True)
        fp.unlink()
        sess=onnx_session(onnx)
        _,h,_=get_outputs(sess,train,tok,length)
        proto=np.stack([h[[y==l for y,_ in train]].mean(axis=0) for l in labels])
        proto=proto/np.maximum(np.linalg.norm(proto,axis=1,keepdims=True),1e-8)
        np.save(out/(group+'.prototypes.npy'),proto.astype(np.float32),allow_pickle=False)
        for name,rows in splits.items():
            z,h,ms=get_outputs(sess,rows,tok,length,batch=1 if name=='test' else 10)
            raw[name][group]=(z,h@proto.T)
            if name=='test':timings[group]=statistics.median(ms)
        del sess;gc.collect()
        files[group]=dict(bytes=onnx.stat().st_size,sha256=train_moe.sha(onnx))
        print('EXPORTED',group,files[group],flush=True)
    def blend(split,alpha,scale):
        return {g:ranks(alpha*probs(z)+(1-alpha)*probs(scale*h),labels) for g,(z,h) in raw[split].items()}
    # Dev-only policy prioritizes correct selection and penalizes an incorrect
    # card 3x more than a missed one. Gate confidence chooses original ORION
    # instead of a specialized model. No second encoder run within a query.
    baseline_dev=summary(dev,[(x[0],x[1]) for x in prep['dev']])
    best=None
    for alpha in (0.,.25,.5,.75,1.):
      for scale in (20.,40.,70.):
        rr=blend('dev',alpha,scale)
        for t in (.15,.25,.35,.5,.65,.8,.9,.95,.99):
          for m in (.025,.05,.1,.2):
            for g in (.0,.35,.45,.55,.65,.75,.85,.95,1.01):
                s=score_rows(dev,prep['dev'],rr,t,m,g)
                used=sum(x['source'].startswith('moe') for x in s['cases'])
                key=(s['correct']-3*s['wrong'],-s['wrong'],s['correct'],used,t,m,g)
                if best is None or key>best[0]:best=(key,alpha,scale,t,m,g)
    key,alpha,scale,t,m,g=best
    cfg=dict(labels=labels,groups=groups,max_len=length,head_weight=alpha,prototype_scale=scale,threshold=t,margin=m,gate_threshold=g,active_experts=1,enabled=g<=1,trainable_parameters=meta['trained_parameters'],active_trainable_parameters=meta['active_expert_trainable'],policy='lexical + NOVA; then top-1 expert if gate confident, otherwise ORION')
    (out/'inference.json').write_text(json.dumps(cfg,indent=2))
    report=dict(configuration=cfg,gate=gate_stats,onnx=files,median_cpu_inference_ms=timings,trainable=meta['trained_parameters'],changed=meta['changed_parameters'],nonzero_gradient=meta['nonzero_grad_parameters'])
    for name,rows in splits.items():
        rr=blend(name,alpha,scale)
        old=summary(rows,[(x[0],x[1]) for x in prep[name]])
        new=score_rows(rows,prep[name],rr,t,m,g)
        all_moe=score_rows(rows,prep[name],rr,t,m,0)
        gate_top=sum(rr[prep[name][i][2]][i][0][0]==y for i,(y,q) in enumerate(rows))
        oracle_top=sum(rr[mc.LABEL_GROUP[y]][i][0][0]==y for i,(y,q) in enumerate(rows))
        report[name]=dict(orion=old,helios=new,moe_always=all_moe,gate_top1=gate_top,oracle_top1=oracle_top,count=len(rows))
    (out/'eval_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print('POLICY',cfg,flush=True)
    for name in splits:
        print(name,{k:{kk:vv for kk,vv in v.items() if kk!='cases'} if isinstance(v,dict) else v for k,v in report[name].items()},flush=True)
if __name__=='__main__':main()
