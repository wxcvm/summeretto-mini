import unittest
from dataclasses import asdict
import torch
from model import UnicodeHybrid
from moe12 import MiniMoE
from budget11 import Config
from vocab40 import grow,migrate,update
class Vocab40Tests(unittest.TestCase):
    def test_chinese(self):
        old=UnicodeHybrid(['记'],[]);new=grow(old,['记测试测试 return return']*10,280)
        self.assertEqual(new.decode(new.encode('记测试🙂')),'记测试🙂');self.assertLess(len(new.encode('记测试')),len(old.encode('记测试')))
    def test_moments(self):
        torch.manual_seed(40);old=UnicodeHybrid(['记'],[]);new=grow(old,['记测试测试 return return']*10,280);c=Config(1,32,4,2,48,old.vocab);m=MiniMoE(c,16);o=torch.optim.AdamW(m.parameters(),foreach=False)
        update(m,o,torch.tensor([old.encode('test',bos=True,eos=True)]));ck=dict(config=asdict(c),context=16,state=m.state_dict(),optimizer=o.state_dict(),rng=torch.get_rng_state());n,p,_,ids=migrate(ck,old,new,32)
        self.assertIs(n.emb.weight,n.head.weight);torch.testing.assert_close(p.state[n.emb.weight]['exp_avg'][ids],o.state[m.emb.weight]['exp_avg'],rtol=0,atol=0);mask=torch.ones(new.vocab,dtype=torch.bool);mask[ids]=False;self.assertEqual(int(p.state[n.emb.weight]['exp_avg'][mask].count_nonzero()),0);self.assertEqual(int(p.state[n.emb.weight]['step']),int(o.state[m.emb.weight]['step']))
