"""Experimental partial full-weight SFT for LFM3. No change to model architecture.
Run on a trusted local copy of the pinned upstream code and weights.
Training, validation and test JSONL contain prompt/answer pairs.
"""
import argparse,hashlib,json,random,time,math,os
from pathlib import Path
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM,AutoTokenizer
HERE=Path(__file__).parent
def read(p):return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def select(m,target):
    # Train complete parameter tensors in descending decoder layer order.
    # Embeddings/lm_head remain frozen and tied. Never count them twice.
    names={id(p):name for name,p in m.named_parameters()}
    for p in m.parameters():p.requires_grad_(False)
    chosen=[];total=0
    for layer in reversed(m.model.layers):
        for p in layer.parameters():
            if id(p) not in names:continue
            p.requires_grad_(True);chosen.append((names[id(p)],p));total+=p.numel()
            if total>=target:return chosen,total
    raise ValueError(f'Only {total} selectable parameters')
def encode(tok,row,max_len):
    chat=[{'role':'user','content':row['prompt']}]
    prefix=tok.apply_chat_template(chat,add_generation_prompt=True,tokenize=False,enable_thinking=False)
    full=tok.apply_chat_template(chat+[{'role':'assistant','content':row['answer']}],add_generation_prompt=False,tokenize=False,enable_thinking=False)
    if not full.startswith(prefix):raise ValueError('Assistant prefix mismatch')
    p=tok(prefix,add_special_tokens=False).input_ids
    a=tok(full[len(prefix):],add_special_tokens=False).input_ids
    if len(p)+len(a)>max_len or not a:return None
    ids=torch.tensor([p+a],dtype=torch.long)
    return ids,len(p),len(a)
def compat():
    # Pinned upstream model requests CPU-irrelevant helpers not present in the
    # installed 5.12.1 build. No fused kernels or accelerate hooks are used here.
    import transformers.integrations as integrations
    import transformers.integrations.accelerate as accelerate
    import transformers.masking_utils as masking
    def noop(*args,**kwargs):return lambda f:f
    if not hasattr(integrations,'use_kernel_func_from_hub_with_fallback'):
        integrations.use_kernel_func_from_hub_with_fallback=noop
    if not hasattr(accelerate,'force_accelerate_hooks'):
        accelerate.force_accelerate_hooks=noop
    if not hasattr(masking,'create_recurrent_attention_mask'):
        def unavailable(*a,**kw):
            raise RuntimeError('Cache/packed recurrent masks unsupported in this compatibility path')
        masking.create_recurrent_attention_mask=unavailable

def loss_for(model,encoded,device):
    ids,p,n=encoded;ids=ids.to(device)
    with torch.autocast(device_type=device.type,dtype=torch.bfloat16 if device.type=='cpu' else torch.float16,cache_enabled=False):
        # Single unpadded sequence, no cache, max length below 256-window.
        # Full/sliding masks are identical when sequence <= window.
        if ids.size(1)>model.config.sliding_window:raise ValueError('Sequence exceeds sliding window')
        size=ids.size(1);dtype=model.model.embed_tokens.weight.dtype
        causal=torch.full((size,size),float('-inf'),device=device,dtype=dtype).triu(1)[None,None]
        mask={'full_attention':causal,'sliding_attention':causal,'conv':None}
        h=model.model(input_ids=ids,use_cache=False,attention_mask=mask).last_hidden_state
        logits=model.lm_head(h[:,p-1:p+n-1,:])
        labels=ids[:,p:p+n]
        l=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]).float(),labels.reshape(-1))
    return l,int((logits.argmax(-1)==labels).sum()),n
def evaluate(model,rows,device):
    model.eval();tot=correct=n=0
    with torch.no_grad():
        for row in rows:
            l,c,k=loss_for(model,row,device);tot+=float(l)*k;correct+=c;n+=k
    return {'loss':tot/n,'teacher_forced_accuracy':correct/n,'tokens':n,'examples':len(rows)}
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
    return h.hexdigest()
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--base',required=True,type=Path);a.add_argument('--output',required=True,type=Path)
    a.add_argument('--target',type=int,default=300_000_000);a.add_argument('--steps',type=int,default=100)
    a.add_argument('--eval-count',type=int,default=24);a.add_argument('--threads',type=int,default=6)
    a.add_argument('--max-length',type=int,default=192);a.add_argument('--lr',type=float,default=2e-5)
    a.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=a.parse_args();torch.manual_seed(29);random.seed(29);torch.set_num_threads(args.threads)
    dev=torch.device(args.device)
    args.output.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(args.base,trust_remote_code=True,local_files_only=True)
    compat()
    model=AutoModelForCausalLM.from_pretrained(args.base,trust_remote_code=True,local_files_only=True,dtype=torch.bfloat16 if dev.type=='cpu' else torch.float16,attn_implementation='eager').to(dev)
    model.config.use_cache=False
    chosen,total=select(model,args.target)
    # FP32 trainable weights to avoid quantization swallowing small parameter updates.
    for _,p in chosen:p.data=p.data.float()
    m=sum(p.numel() for p in model.parameters())
    print('parameters',m,'selected',total,'tensors',len(chosen),flush=True)
    if total<args.target:raise RuntimeError('Target not achieved')
    train=read(HERE/'train.jsonl');validation=read(HERE/'validation.jsonl');test=read(HERE/'test.jsonl')
    sets=[{x['prompt'] for x in p} for p in [train,validation,test]]
    assert not any(sets[i]&sets[j] for i in range(3) for j in range(i))
    # Interleave manually authored knowledge with algorithmic tasks, preserving distinct prompts.
    factual=[r for r in train if r["skill"]=="knowledge"]; synthetic=[r for r in train if r["skill"]!="knowledge"]
    random.shuffle(factual);random.shuffle(synthetic)
    train=[r for pair in zip(factual,synthetic) for r in pair]+synthetic[len(factual):]
    def enc(rows):return [x for r in rows if (x:=encode(tok,r,args.max_length)) is not None]
    tr=enc(train);va=enc(validation[:args.eval_count]);te=enc(test[:args.eval_count])
    if not tr or not va or not te:raise RuntimeError('Empty split after truncation')
    before=evaluate(model,va,dev);testbefore=evaluate(model,te,dev)
    print('baseline',before,testbefore,flush=True)
    # Memory-efficient factored optimizer; no full Adam moments.
    opt=torch.optim.Adafactor([p for _,p in chosen],lr=args.lr,weight_decay=0)
    # Track actual updated weights against immutable on-disk BF16 tensors.
    touched=set();history=[];start=time.time()
    model.train()
    for i in range(args.steps):
        ids=tr[i%len(tr)];opt.zero_grad(set_to_none=True)
        loss,c,n=loss_for(model,ids,dev)
        if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for _,p in chosen],1.0)
        for name,p in chosen:
            if p.grad is not None and torch.count_nonzero(p.grad).item():touched.add(name)
        opt.step()
        history.append(dict(step=i+1,loss=float(loss),tokens=n,teacher_forced_accuracy=c/n))
        if (i+1)%5==0 or i==0:print('step',i+1,'loss',round(float(loss),4),'seconds',round(time.time()-start,1),flush=True)
    opt.zero_grad(set_to_none=True)
    after=evaluate(model,va,dev);testafter=evaluate(model,te,dev)
    print('after',after,testafter,flush=True)
    # Count distinct scalar values differing from original at FP32 and deployment precision.
    from safetensors import safe_open
    changed=changed_deploy=0;deploy={}
    with safe_open(str(args.base/'model.safetensors'),framework='pt',device='cpu') as src:
        for name,p in chosen:
            x=p.detach().cpu();orig=src.get_tensor(name)
            changed+=int(torch.count_nonzero(x!=orig.float()))
            q=x.to(orig.dtype).contiguous()
            changed_deploy+=int(torch.count_nonzero(q!=orig))
            deploy[name]=q
    ckpt=args.output/'partial-finetuned.safetensors';save_file(deploy,str(ckpt))
    report=dict(total_parameters=m,selected_parameters=total,changed_parameters_fp32=changed,changed_parameters_deployment=changed_deploy,
        parameter_tensors_with_nonzero_grad=len(touched),selected_tensors=len(chosen),steps=args.steps,corpus_size=len(train),used_training_examples=min(args.steps,len(tr)),
        validation_before=before,validation_after=after,test_before=testbefore,test_after=testafter,
        seconds=round(time.time()-start,2),checkpoint_sha256=sha(ckpt),history=history,pinned_base_revision='f72dfe953f534820b0cbbbff63b003fd2d43ced5',
        note='Teacher-forced token metrics on a small synthetic seed corpus; no proof of broad generation gains, no GPU performance measured.')
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k!='history'},indent=2),flush=True)
if __name__=='__main__':main()
