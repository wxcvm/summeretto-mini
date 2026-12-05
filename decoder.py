import torch,codecs,json,ast,sys,hashlib
from pathlib import Path
from model import Dense,UnicodeHybrid,generate
torch.set_num_threads(3)
prompts=['图书馆的窗边','公交车停稳以后，','如果测量结果不同，','山里的天气变化很快，','The engineer checked the','At the end of the meeting,','A small bird landed on','To compare the results,','def is_even(n):\n    ','def count_words(text):\n    ','def first_item(items):\n    ','def absolute_value(x):\n    ']
def transition(p,b):
 d=codecs.getincrementaldecoder('utf8')('strict')
 try:d.decode(p+b,final=False);return d.getstate()[0]
 except UnicodeError:return None
@torch.inference_mode()
def decode(m,t,q,repeat=False,n=40):
 ids=t.encode(q,bos=True);out=[];pending=b'';cache={};parts=t.bpe.parts+[c.encode() for c in t.chars];stop='budget'
 for i in range(n):
  z=m(torch.tensor([ids+out]))[0,-1].clone();z[:2]=-torch.inf;key=(pending,i==n-1)
  if key not in cache:
   trans=[transition(pending,b) for b in parts];mask=torch.tensor([x is None or (i==n-1 and bool(x)) for x in trans]);mask[2]=bool(pending);cache[key]=trans,mask
  trans,mask=cache[key];z[mask]=-torch.inf
  if repeat and len(out)>=2:
   blocked={out[j+2] for j in range(len(out)-2) if out[j:j+2]==out[-2:]}
   if blocked:z[list(blocked)]=-torch.inf
  if not torch.isfinite(z).any():stop='no_valid_token';break
  v=int(z.argmax());
  if v==2:stop='eos';break
  out.append(v);pending=trans[v]
 data=b''.join(parts[i] for i in out)
 if pending:data=data[:-len(pending)]
 return dict(prompt=q,text=data.decode(),valid_utf8=not pending,tokens=len(out),stop=stop)
