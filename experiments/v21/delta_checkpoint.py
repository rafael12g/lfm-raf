"""Lossless BF16 XOR delta relative to an exactly identified base, compressed with ZIP.
The reconstructed values (not an approximate LoRA) are byte-for-byte identical.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def pack(base,patch,output,meta):
 if output.exists():raise FileExistsError(output)
 arr={}
 with safe_open(str(base),framework='pt',device='cpu') as src,safe_open(str(patch),framework='pt',device='cpu') as dst:
  for n in dst.keys():
   a=src.get_tensor(n);b=dst.get_tensor(n)
   assert a.dtype==b.dtype==torch.bfloat16 and a.shape==b.shape
   arr[n]=np.bitwise_xor(a.view(torch.uint16).numpy(),b.view(torch.uint16).numpy())
 np.savez_compressed(output,**arr)
 meta.write_text(json.dumps({'base_sha256':sha(base),'patch_sha256':sha(patch),'delta_sha256':sha(output),'format':'bf16-xor-npz-v1','tensors':sorted(arr)},indent=2),encoding='utf-8')
def unpack(base,delta,output,meta):
 if output.exists():raise FileExistsError(output)
 m=json.loads(meta.read_text())
 if sha(base)!=m['base_sha256'] or sha(delta)!=m['delta_sha256']:raise ValueError('Base or delta SHA-256 mismatch')
 tensors={}
 with safe_open(str(base),framework='pt',device='cpu') as src,np.load(delta,allow_pickle=False) as data:
  assert sorted(data.files)==m['tensors']
  for n in data.files:
   a=src.get_tensor(n);d=data[n]
   assert a.dtype==torch.bfloat16 and d.dtype==np.uint16 and tuple(d.shape)==tuple(a.shape)
   tensors[n]=torch.from_numpy(np.bitwise_xor(a.view(torch.uint16).numpy(),d)).view(torch.bfloat16).contiguous()
 save_file(tensors,str(output))
 if sha(output)!=m['patch_sha256']:
  output.unlink();raise ValueError('Reconstructed checkpoint SHA-256 differs')
 print('Verified exact reconstructed checkpoint',output)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['pack','unpack']);p.add_argument('--base',required=True,type=Path);p.add_argument('--input',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--metadata',required=True,type=Path);a=p.parse_args()
 (pack if a.mode=='pack' else unpack)(a.base,a.input,a.output,a.metadata)
