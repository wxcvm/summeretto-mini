import torch, json, random, math, time, argparse, hashlib
from torch import nn
from torch.nn import functional as F
from pathlib import Path
from tokenizer import ByteBPE
from collections import Counter
R=Path(__file__).parent
class UnicodeHybrid:
 def __init__(self,chars,merges):
  self.chars=chars;self.bpe=ByteBPE(merges);self.offset=self.bpe.vocab;self.ids={c:i+self.offset for i,c in enumerate(chars)};self.vocab=self.offset+len(chars)
 def encode(self,s,bos=False,eos=False):
  import re
  a=[1] if bos else []
  for chunk in re.findall(r'[\x00-\x7f]+|[^\x00-\x7f]',s):
   if chunk.isascii():a.extend(self.bpe.encode(chunk))
   else:a.extend([self.ids[chunk]] if chunk in self.ids else [v+3 for v in chunk.encode('utf-8')])
  if eos:a.append(2)
  return a
 def decode(self,ids,errors='strict'):
  b=bytearray()
  for i in ids:
   if 3<=i<self.offset:b.extend(self.bpe.parts[i])
   elif i>=self.offset:b.extend(self.chars[i-self.offset].encode('utf-8'))
  return b.decode('utf-8',errors=errors)
class Dense(nn.Module):
 def __init__(self,vocab,width=128,context=192,layers=4):
  super().__init__();self.context=context;self.emb=nn.Embedding(vocab,width);self.pos=nn.Embedding(context,width);self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(width,4,width*3,dropout=0,batch_first=True,norm_first=True,activation='gelu') for _ in range(layers)]);self.norm=nn.LayerNorm(width);self.head=nn.Linear(width,vocab,bias=False);self.head.weight=self.emb.weight;nn.init.normal_(self.emb.weight,std=.02);nn.init.normal_(self.pos.weight,std=.02)
 def forward(self,x):
  x=x[:,-self.context:];n=x.shape[1];h=self.emb(x)+self.pos(torch.arange(n,device=x.device));mask=torch.ones(n,n,dtype=torch.bool,device=x.device).triu(1)
  for b in self.blocks:h=b(h,src_mask=mask,is_causal=True)
  return self.head(self.norm(h))
def rows(docs,t):
 out=[]
 for s in docs:
  a=t.encode(s,bos=True,eos=True)
  for i in range(0,len(a)-1,64):
   x=torch.tensor(a[i:i+65]);out.append((x[:-1],x[1:]))
 return out
def batch(items):
 n=max(len(x) for x,y in items);x=torch.zeros(len(items),n,dtype=torch.long);y=torch.full_like(x,-100)
 for i,(a,b) in enumerate(items):x[i,:len(a)]=a;y[i,:len(b)]=b
 return x,y
@torch.no_grad()
def evaluate(model,sets,docs):
 model.eval();out={}
 for k,rs in sets.items():
  loss=n=ok=0
  for i in range(0,len(rs),8):
   x,y=batch(rs[i:i+8]);z=model(x);m=y!=-100;loss+=float(F.cross_entropy(z[m],y[m],reduction='sum'));n+=int(m.sum());ok+=int((z[m].argmax(-1)==y[m]).sum())
  out[k]={'loss':loss/n,'accuracy':ok/n,'tokens':n,'bits_per_utf8_byte_including_eos':loss/math.log(2)/sum(len(s.encode()) for s in docs[k])}
 return out
@torch.no_grad()
def generate(model,t,prompt,n=40):
 model.eval();ids=t.encode(prompt,bos=True);out=[]
 for _ in range(n):
  z=model(torch.tensor([ids]))[0,-1].clone();z[:2]=-torch.inf;v=int(z.argmax())
  if v==2:break
  ids.append(v);out.append(v)
 try:s=t.decode(out);valid=True
 except UnicodeDecodeError:s=t.decode(out,errors='replace');valid=False
 return dict(prompt=prompt,text=s,tokens=len(out),unique=len(set(out)),valid_utf8=valid)
