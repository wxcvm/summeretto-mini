import argparse,json,random,hashlib
from pathlib import Path
import torch
from torch.nn.functional import cross_entropy as ce
from model import Dense,UnicodeHybrid,batch,rows,evaluate
from decoder import decode

def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('outputs'));p.add_argument('--steps',type=int,default=40);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(3);torch.manual_seed(606);rng=random.Random(606)
 c=torch.load(a.base,map_location='cpu',weights_only=True);t=UnicodeHybrid(c['chars'],c['merges']);m=Dense(t.vocab,context=c['context'],layers=c['layers']);m.load_state_dict(c['state']);initial={k:v.detach().clone() for k,v in m.state_dict().items()}
 def make(lo,hi,transfer=False):
  forms=[('计算：{a}与{b}的和。\n结果：',1),('计算：从{a}中减去{b}。\n结果：',-1)] if transfer else [('问：{a}加{b}等于多少？\n答：',1),('问：{a}减{b}等于多少？\n答：',-1),('Q: {a} + {b} = ?\nA: ',1),('Q: {a} - {b} = ?\nA: ',-1)]
  return [(f.format(a=x,b=y),str(x+s*y)+'\n') for x in range(lo,hi) for y in range(1,6) for f,s in forms]
 tr=make(6,15);val=make(15,18);test=make(18,21);transfer=make(18,21,True);assert not ({q for q,b in tr}&{q for q,b in val+test+transfer})
 replay={'zh':['清晨的薄雾散去，远处的山坡渐渐清晰。','修理机器前，应先关闭电源并检查说明书。','记录实验结果时，要注明单位和测量条件。','雨水沿着屋檐落下，庭院里积起小水洼。'],'en':['The researcher checked the units before comparing the measurements.','Keep a record of the original values before making corrections.','The boat crossed the river in the early morning.'],'code':['def add(a, b):\n    return a + b\n','def subtract(a, b):\n    return a - b\n','def square(x):\n    return x*x\n','def last(xs):\n    return xs[-1]\n']}
 guard={'zh':['秋日的微风掠过湖面，岸边的芦苇轻轻摆动。','在解释结果之前，应该区分观测事实和个人推测。'],'en':['A careful observer records unexpected changes in the experiment.','The narrow staircase led to a small reading room.'],'code':['def midpoint(a,b):\n    return (a+b)/2\n','def has_items(xs):\n    return bool(xs)\n']}
 def row(q,b):
  x=t.encode(q,bos=True);s=torch.tensor(x+t.encode(b,eos=True));y=s[1:].clone();y[:len(x)-1]=-100;return s[:-1],y
 @torch.no_grad()
 def lossset(ds):
  m.eval();total=n=0
  for i in range(0,len(ds),16):
   x,y=batch([row(q,b) for q,b in ds[i:i+16]]);total+=float(ce(m(x).flatten(0,1),y.flatten(),ignore_index=-100,reduction='sum'));n+=int((y!=-100).sum())
  return total/n
 def check(ds):
  out=[]
  for q,b in ds[::5]:
   g=decode(m,t,q,False,n=10);out.append(dict(prompt=q,expected=b.strip(),output=g['text'],exact=g['text'].strip()==b.strip()))
  return dict(loss=lossset(ds),exact=sum(x['exact'] for x in out),generated_count=len(out),outputs=out)
 def evalall():return dict(held_numbers=check(test),new_wording=check(transfer),guard=evaluate(m,{k:rows(v,t) for k,v in guard.items()},guard))
 r=dict(scope='synthetic arithmetic QA, not general reasoning',seed=606,params=sum(p.numel() for p in m.parameters()),context=m.context,base_sha256=hashlib.sha256(a.base.read_bytes()).hexdigest(),train_examples=len(tr),validation_examples=len(val),test_examples=len(test),transfer_examples=len(transfer),before=evalall(),history=[]);print('BEFORE',r['before']['held_numbers']['loss'],flush=True)
 rr={k:rows(v,t) for k,v in replay.items()};opt=torch.optim.AdamW(m.parameters(),lr=.00025);best=(lossset(val),0,initial);targets=0
 for step in range(1,a.steps+1):
  m.train();items=[row(q,b) for q,b in rng.sample(tr,12)]+[rng.choice(rr[k]) for k in rr for _ in range(3)];x,y=batch(items);opt.zero_grad();loss=ce(m(x).flatten(0,1),y.flatten(),ignore_index=-100);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();targets+=int((y!=-100).sum())
  if step%20==0 or step==a.steps:
   v=lossset(val);r['history'].append(dict(step=step,val_loss=v));print('STEP',step,v,flush=True)
   if v<best[0]:best=(v,step,{k:w.detach().clone() for k,w in m.state_dict().items()})
 m.load_state_dict(best[2]);m.eval();r.update(steps=a.steps,selected_step=best[1],targets=targets,changed=sum(int((w.detach()!=initial[k]).sum()) for k,w in m.named_parameters()),after=evalall());out=a.out/'candidate.pt';torch.save(dict(c,format='mini_v50_sprint06_arithmetic',state=best[2]),out);clone=Dense(t.vocab,context=c['context'],layers=c['layers']);clone.load_state_dict(torch.load(out,weights_only=True)['state']);clone.eval();x,_=batch([row(*tr[0])]);torch.testing.assert_close(m(x),clone(x));r['reload']=True;r['sha256']=hashlib.sha256(out.read_bytes()).hexdigest();(a.out/'results.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8');print('DONE',r['after']['held_numbers']['loss'],r['after']['held_numbers']['exact'],r['after']['new_wording']['exact'],flush=True)
if __name__=='__main__':main()
