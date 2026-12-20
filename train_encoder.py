"""Fine-tune French pretrained CamemBERT on technical knowledge-card routing.
Training runs offline once the base checkpoint is available.
No language model weights are altered. No generated code is executed.
"""
from pathlib import Path
import argparse, json, math, random, time, hashlib
import torch
from torch import nn
from transformers import AutoTokenizer, CamembertModel
from safetensors.torch import save_file, load_file

ROOT=Path(__file__).resolve().parent
TRAIN=ROOT/'training'
def load_rows():
    label=None; split=0; rows=[[],[],[]]
    for line in (TRAIN/'topics.txt').read_text(encoding='utf-8').splitlines():
        if line.startswith('['): label=line[1:-1];split=0
        elif line=='--': split+=1
        elif line.strip():rows[split].append((label,line.strip()))
    for line in (TRAIN/'extra_train.tsv').read_text(encoding='utf-8').splitlines():
        if line.strip():
            y,q=line.split('\t',1); rows[0].append((y,q))
    # Domain source cards are extra supervised training data only.
    for c in json.loads((ROOT/'knowledge.json').read_text(encoding='utf-8')):
        rows[0].append((c['id'],c['title']))
        for fact in c['facts']:
            rows[0].append((c['id'],fact))
    seen=set()
    for part in rows:
        for label,text in part:
            k=text.strip().casefold()
            if k in seen:raise ValueError('Duplicate split row: '+text)
            seen.add(k)
    return rows

class RouterEncoder(nn.Module):
    def __init__(self, base_dir, num_labels):
        super().__init__()
        self.encoder=CamembertModel.from_pretrained(str(base_dir),local_files_only=True,add_pooling_layer=False)
        self.head=nn.Sequential(nn.LayerNorm(768),nn.Dropout(0.1),nn.Linear(768,num_labels))
    def pool(self,input_ids,attention_mask):
        hidden=self.encoder(input_ids=input_ids,attention_mask=attention_mask,return_dict=False)[0]
        mask=attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled=(hidden*mask).sum(dim=1)/mask.sum(dim=1).clamp(min=1)
        return pooled
    def forward(self,input_ids,attention_mask):
        return self.head(self.pool(input_ids,attention_mask))

def batch_rows(rows,tokenizer,labels,max_len,batch,shuffle=False):
    indices=list(range(len(rows)))
    if shuffle:random.shuffle(indices)
    for i in range(0,len(indices),batch):
        chunk=[rows[k] for k in indices[i:i+batch]]
        toks=tokenizer([q for _,q in chunk],return_tensors='pt',padding=True,truncation=True,max_length=max_len)
        yield toks['input_ids'],toks['attention_mask'],torch.tensor([labels.index(y) for y,_ in chunk])

@torch.no_grad()
def eval_rows(model,rows,tokenizer,labels,length,batch):
    model.eval()
    logits=[];ys=[]
    for ids,mask,y in batch_rows(rows,tokenizer,labels,length,batch):
        logits.append(model(ids,mask));ys.append(y)
    z=torch.cat(logits); y=torch.cat(ys)
    return float((z.argmax(-1)==y).float().mean()),float(nn.functional.cross_entropy(z,y)),z

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base',required=True)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--max-len',type=int,default=48)
    p.add_argument('--output',default=str(TRAIN/'encoder'))
    p.add_argument('--init-trainable',help='Optional prior ORION safetensors checkpoint, not an LFM3 adapter')
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    random.seed(18);torch.manual_seed(18)
    train,dev,test=load_rows()
    labels=sorted(set(x[0] for x in train))
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    tokenizer=AutoTokenizer.from_pretrained(a.base,local_files_only=True,use_fast=True)
    tokenizer.backend_tokenizer.save(str(out/'tokenizer.json'))
    model=RouterEncoder(a.base,len(labels))
    # Embeddings and first transformer layer frozen. All remaining transformer
    # parameters and head receive actual backprop, not just a newly added head.
    for p0 in model.encoder.embeddings.parameters():p0.requires_grad=False
    for p0 in model.encoder.encoder.layer[0].parameters():p0.requires_grad=False
    active={n:p for n,p in model.named_parameters() if p.requires_grad}
    num_trainable=sum(p.numel() for p in active.values())
    assert num_trainable>=30_000_000 and num_trainable<300_000_000
    if a.init_trainable:
        previous=load_file(a.init_trainable)
        if set(previous)!=set(active):raise ValueError('Checkpoint keys do not match adjustable encoder layers.')
        with torch.no_grad():
            for k,v in active.items():
                if previous[k].shape!=v.shape:raise ValueError('Checkpoint shape mismatch: '+k)
                v.copy_(previous[k].to(v.dtype))
    orig={n:p.detach().clone() for n,p in active.items()}
    active_total=sum(p.numel() for p in model.parameters())
    optimizer=torch.optim.AdamW([{'params':[p for n,p in active.items() if not n.startswith('head.')],'lr':6e-5},
                                  {'params':list(model.head.parameters()),'lr':7e-4}],weight_decay=.01)
    steps=math.ceil(len(train)/a.batch)
    hist=[];best=-1;best_epoch=None;best_loss=float('inf'); seen_grads=None
    start=time.monotonic()
    print(json.dumps(dict(training_examples=len(train),dev_examples=len(dev),test_examples=len(test),labels=len(labels),trainable=num_trainable,total=active_total,steps_per_epoch=steps)),flush=True)
    for epoch in range(1,a.epochs+1):
        model.train()
        total=0.;n=0;correct=0
        for step,(ids,mask,y) in enumerate(batch_rows(train,tokenizer,labels,a.max_len,a.batch,True),1):
            optimizer.zero_grad(set_to_none=True)
            z=model(ids,mask)
            loss=nn.functional.cross_entropy(z,y)
            loss.backward()
            if seen_grads is None:
                seen_grads={k:(p.grad!=0).detach().clone() if p.grad is not None else torch.zeros_like(p,dtype=torch.bool) for k,p in active.items()}
            elif step<=3 and epoch==1:
                for k,p in active.items():
                    if p.grad is not None:seen_grads[k] |= p.grad!=0
            torch.nn.utils.clip_grad_norm_(list(active.values()),1.0)
            optimizer.step()
            total+=float(loss.detach())*len(y);n+=len(y);correct+=int((z.argmax(-1)==y).sum())
            if step%5==0 or step==steps:
                print(f'epoch={epoch} step={step}/{steps} loss={total/n:.4f} acc={correct/n:.3f} time={time.monotonic()-start:.1f}s',flush=True)
        acc,vl,_=eval_rows(model,dev,tokenizer,labels,a.max_len,a.batch)
        hist.append(dict(epoch=epoch,loss=total/n,train_accuracy=correct/n,dev_accuracy=acc,dev_loss=vl,seconds=time.monotonic()-start))
        print('DEV',hist[-1],flush=True)
        if acc>best or (acc==best and vl<best_loss):
            best=acc;best_epoch=epoch;best_loss=vl
            # Save only changed trainable tensors (no pickle).
            changed=sum(int(torch.count_nonzero(p.detach()!=orig[k])) for k,p in active.items())
            grad_count=sum(int(t.sum()) for t in seen_grads.values())
            save_file({k:p.detach().contiguous().cpu() for k,p in active.items()},str(out/'best_trainable.safetensors'))
            meta=dict(base='cmarkea/distilcamembert-base',base_revision='82fb7671777bb680416031dcced25c7bfa6e859b',
                      trainable_parameters=num_trainable,total_parameters=active_total,changed_parameters=changed,nonzero_grad_parameters_first_three_batches=grad_count,
                      initial_checkpoint=bool(a.init_trainable),train_rows=len(train),dev_rows=len(dev),test_rows=len(test),best_epoch=best_epoch,dev_accuracy=best,max_len=a.max_len,
                      labels=labels,seed=18,history=hist,training_seconds=time.monotonic()-start)
            (out/'train_report.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
        # Save complete history even if latest epoch was not best.
        meta=json.loads((out/'train_report.json').read_text())
        meta['history']=hist;meta['training_seconds']=time.monotonic()-start
        (out/'train_report.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('TRAINING_FINISHED',flush=True)

if __name__=='__main__':main()
