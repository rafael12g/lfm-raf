"""Train a sparse, domain-gated mixture of four pretrained transformer experts.
All expert parameters receive real optimizer updates. Frozen common embedding
and first transformer block are copied into each standalone ONNX for portability.
No LFM3 weights are included or changed. Dev selects checkpoints; test held back.
"""
from pathlib import Path
import argparse, json, time, random, math, gc, hashlib
import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer
from safetensors.torch import save_file, load_file
import train_encoder as tr
import moe_config as mc

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training/moe'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def load_moe_rows(include_extra=True):
    train,dev,test=tr.load_rows()
    extra=ROOT/'training/moe_extra_train.tsv'
    if include_extra and extra.exists():
        rows=[tuple(line.split('\t',1)) for line in extra.read_text(encoding='utf-8').splitlines() if line.strip()]
        existing={q.casefold().strip() for _,q in train+dev+test}
        for label,q in rows:
            assert label in mc.LABEL_GROUP and q.casefold().strip() not in existing
            existing.add(q.casefold().strip())
        train+=rows
    return train,dev,test
def freeze(model):
    for p in model.encoder.embeddings.parameters():p.requires_grad=False
    for p in model.encoder.encoder.layer[0].parameters():p.requires_grad=False
    return {k:p for k,p in model.named_parameters() if p.requires_grad}
def train_group(name,train,dev,labels,tok,base,init,out,a):
    random.seed(a.seed+list(mc.GROUPS).index(name)); torch.manual_seed(a.seed+list(mc.GROUPS).index(name))
    primary=[r for r in train if mc.LABEL_GROUP[r[0]]==name]
    # One replay sample for every out-of-domain label. Retaining full 25-way
    # head and replay helps prevent catastrophic forgetting on imperfect gate routes.
    replay=[random.choice([r for r in train if r[0]==y]) for y in labels if mc.LABEL_GROUP[y]!=name]
    samples=primary+replay
    dv=[r for r in dev if mc.LABEL_GROUP[r[0]]==name]
    model=tr.RouterEncoder(base,len(labels));active=freeze(model)
    missing,unexpected=model.load_state_dict(init,strict=False)
    assert not unexpected and all(n.startswith(('encoder.embeddings.','encoder.encoder.layer.0.')) for n in missing)
    assert sorted(active)==sorted(init)
    nparams=sum(p.numel() for p in active.values())
    original={k:p.detach().clone() for k,p in active.items()}
    prior=None
    if a.resume_dir:
        prior_dir=Path(a.resume_dir)
        prior=json.loads((prior_dir/(name+'.json')).read_text())
        model.load_state_dict(load_file(str(prior_dir/(name+'.safetensors'))),strict=False)
    gradient_seen={k:torch.zeros_like(p,dtype=torch.bool) for k,p in active.items()}
    optim=torch.optim.AdamW([{'params':[p for k,p in active.items() if not k.startswith('head.')],'lr':a.lr},
                             {'params':list(model.head.parameters()),'lr':a.lr*3}],weight_decay=.01,foreach=True)
    bacc,bloss,_=tr.eval_rows(model,dv,tok,labels,a.max_len,a.batch)
    hist=list(prior['history']) if prior else [];best=(bacc,-bloss) if prior else (-1.,-float('inf'));steps=math.ceil(len(samples)/a.batch);started=time.monotonic()
    print(f'EXPERT {name} rows={len(primary)} replay={len(replay)} dev={len(dv)} params={nparams} initial_dev={bacc:.4f}',flush=True)
    dest=out/(name+'.safetensors')
    if prior:
        import shutil
        shutil.copyfile(Path(a.resume_dir)/(name+'.safetensors'),dest)
        meta={**prior,'stage2_initial_dev_accuracy':bacc,'stage2_initial_dev_loss':bloss,
              'primary_train':len(primary),'replay_train':len(replay)}
        (out/(name+'.json')).write_text(json.dumps(meta,indent=2))
    offset=len(hist)
    for epoch in range(1,a.epochs+1):
        model.train();sum_loss=0.;correct=0;total=0
        for step,(ids,mask,y) in enumerate(tr.batch_rows(samples,tok,labels,a.max_len,a.batch,True),1):
            optim.zero_grad(set_to_none=True)
            z=model(ids,mask);loss=nn.functional.cross_entropy(z,y)
            loss.backward()
            # Track observed nonzero elements, not just requires_grad or total model size.
            for k,p in active.items():
                if p.grad is not None:gradient_seen[k] |= p.grad.detach()!=0
            torch.nn.utils.clip_grad_norm_(list(active.values()),1.)
            optim.step()
            sum_loss+=float(loss.detach())*len(y);correct+=int((z.argmax(-1)==y).sum());total+=len(y)
            if step%3==0 or step==steps:
                print(f'{name} epoch={epoch} step={step}/{steps} loss={sum_loss/total:.4f} acc={correct/total:.3f} sec={time.monotonic()-started:.1f}',flush=True)
        acc,vl,_=tr.eval_rows(model,dv,tok,labels,a.max_len,a.batch)
        row=dict(epoch=epoch+offset,train_loss=sum_loss/total,train_accuracy=correct/total,dev_accuracy=acc,dev_loss=vl,seconds=time.monotonic()-started)
        hist.append(row);print('DEV',name,row,flush=True)
        if (acc,-vl)>best:
            best=(acc,-vl)
            changed=sum(int(torch.count_nonzero(p.detach()!=original[k])) for k,p in active.items())
            nonzero=sum(int(t.sum()) for t in gradient_seen.values())
            save_file({k:p.detach().cpu().contiguous() for k,p in active.items()},str(dest))
            meta=dict(name=name,parameters=nparams,changed_parameters=changed,nonzero_grad_parameters=nonzero,primary_train=len(primary),replay_train=len(replay),dev_rows=len(dv),initial_dev_accuracy=bacc,initial_dev_loss=bloss,best_epoch=epoch+offset,dev_accuracy=acc,dev_loss=vl,history=hist,checkpoint_sha256=sha(dest),seconds=time.monotonic()-started)
            (out/(name+'.json')).write_text(json.dumps(meta,indent=2))
        meta=json.loads((out/(name+'.json')).read_text());meta['history']=hist;meta['seconds']=time.monotonic()-started+(prior['seconds'] if prior else 0);meta['initial_dev_accuracy']=prior['initial_dev_accuracy'] if prior else bacc;meta['initial_dev_loss']=prior['initial_dev_loss'] if prior else bloss;meta['stage2_nonzero_grad_parameters']=sum(int(t.sum()) for t in gradient_seen.values()) if prior else 0
        (out/(name+'.json')).write_text(json.dumps(meta,indent=2))
    print('EXPERT_DONE',name,meta['changed_parameters'],meta['nonzero_grad_parameters'],flush=True)
    del model,active,original,gradient_seen,optim;gc.collect()
    return meta

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base',required=True);p.add_argument('--init',required=True)
    p.add_argument('--output',default=str(OUT));p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--batch',type=int,default=16)
    p.add_argument('--max-len',type=int,default=40);p.add_argument('--lr',type=float,default=2e-5);p.add_argument('--seed',type=int,default=20)
    p.add_argument('--legacy-corpus',action='store_true',help='Use original 464 rows for the first stage')
    p.add_argument('--resume-dir',help='Continue all experts from an earlier checkpoint directory, retaining best dev checkpoint')
    p.add_argument('--groups',nargs='*',choices=list(mc.GROUPS),default=list(mc.GROUPS))
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    train,dev,test=load_moe_rows(not a.legacy_corpus);labels=sorted(set(x[0] for x in train))
    assert set(labels)==set(mc.LABEL_GROUP)
    tok=AutoTokenizer.from_pretrained(a.base,local_files_only=True,use_fast=True)
    tok.backend_tokenizer.save(str(out/'tokenizer.json'))
    init=load_file(a.init);t=time.monotonic()
    reports=[]
    for group in a.groups:
        reports.append(train_group(group,train,dev,labels,tok,a.base,init,out,a))
        report=dict(base='cmarkea/distilcamembert-base',base_revision='82fb7671777bb680416031dcced25c7bfa6e859b',init_sha256=sha(Path(a.init)),train_rows=len(train),dev_rows=len(dev),test_rows=len(test),labels=labels,groups=mc.GROUPS,epochs=a.epochs,resumed_from_prior=bool(a.resume_dir),max_len=a.max_len,seed=a.seed,learning_rate=a.lr,experts=reports,trained_parameters=sum(r['parameters'] for r in reports),changed_parameters=sum(r['changed_parameters'] for r in reports),nonzero_grad_parameters=sum(r['nonzero_grad_parameters'] for r in reports),active_expert_trainable=reports[0]['parameters'],training_seconds=time.monotonic()-t)
        (out/'train_report.json').write_text(json.dumps(report,indent=2))
    print('TRAINING_FINISHED',report['trained_parameters'],report['changed_parameters'],flush=True)
if __name__=='__main__':main()
