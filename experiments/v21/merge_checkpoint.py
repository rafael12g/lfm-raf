"""Reconstruct an HF directory without executing model code. Never overwrite the original."""
import argparse,hashlib,json,shutil
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file,load_file
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    a=argparse.ArgumentParser();a.add_argument('--base',required=True,type=Path);a.add_argument('--checkpoint',required=True,type=Path);a.add_argument('--report',required=True,type=Path);a.add_argument('--output',required=True,type=Path)
    args=a.parse_args();report=json.loads(args.report.read_text())
    if args.output.exists():raise FileExistsError('Refusing to overwrite an existing output directory')
    if digest(args.checkpoint)!=report['checkpoint_sha256']:raise ValueError('Checkpoint SHA-256 mismatch')
    source=args.base/'model.safetensors'
    if report.get('base_sha256') and digest(source)!=report['base_sha256']:raise ValueError('Wrong base model')
    if not (args.base/'LICENSE').is_file():raise ValueError('Upstream LICENSE required')
    patch=load_file(args.checkpoint)
    with safe_open(str(source),framework='pt',device='cpu') as src:
        assert set(patch)<=set(src.keys())
        tensors={}
        for name in src.keys():
            old=src.get_tensor(name)
            if name in patch:
                new=patch[name]
                if old.shape!=new.shape or old.dtype!=new.dtype:raise ValueError('Shape/dtype mismatch: '+name)
                tensors[name]=new
            else:tensors[name]=old
        args.output.mkdir()
        save_file(tensors,str(args.output/'model.safetensors'),metadata=src.metadata() or {'format':'pt'})
    for p in args.base.iterdir():
        if p.is_file() and p.name!='model.safetensors' and p.suffix not in ('.part','.bin','.safetensors'):
            shutil.copy2(p,args.output/p.name)
    (args.output/'LFM-RAF-MODIFICATIONS.md').write_text('Experimental LFM-RAF partial fine-tuning of LiquidAI/LFM3-1.7B at revision f72dfe953f534820b0cbbbff63b003fd2d43ced5. The selected decoder weights are replaced; original architecture, tokenizer, and all other tensors are unchanged. Subject to upstream LFM Open License v1.0; original attribution retained. No guarantee of improved quality.\n',encoding='utf-8')
    shutil.copy2(args.report,args.output/'LFM-RAF-training-report.json')
    print('Merged model:',args.output)
if __name__=='__main__':main()
