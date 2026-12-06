import unittest
from dataclasses import asdict
import torch
from model import UnicodeHybrid
from moe12 import MiniMoE
from budget11 import Config
from resume41 import update
from train43 import chinese, tokenizer_growth, migrate, TRAIN, HELD
class Sprint43Tests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2)
    def test_disjoint(self):
        self.assertFalse(set(TRAIN)&set(HELD));self.assertFalse(set(chinese())&set(chinese(True)))
    def test_tokenizer(self):
        old=UnicodeHybrid(['记'],[]);new=tokenizer_growth(old,['record return record return']*12,['记加法加法']*5,280)
        self.assertLessEqual(new.vocab,280);self.assertEqual(new.decode(new.encode('记录加法🙂')),'记录加法🙂');self.assertLess(len(new.encode('加法')),len(old.encode('加法')))
        with self.assertRaises(ValueError):tokenizer_growth(old,[],[],100)
    def test_migration(self):
        torch.manual_seed(43);old=UnicodeHybrid(['记'],[]);new=tokenizer_growth(old,['record return record return']*12,['记加法加法']*5,280)
        c=Config(1,32,4,2,48,old.vocab,4,2);m=MiniMoE(c,16);o=torch.optim.AdamW(m.parameters(),foreach=False)
        update(m,o,[torch.randint(0,old.vocab,(17,))],43,0);m.eval();ck=dict(config=asdict(c),context=16,state=m.state_dict(),optimizer=o.state_dict(),rng=torch.get_rng_state());n,p,_,ids=migrate(ck,old,new,32);n.eval()
        self.assertIs(n.emb.weight,n.head.weight);x=torch.tensor([old.encode('record记',bos=True)])
        with torch.no_grad():torch.testing.assert_close(m(x)[0],n(ids[x])[0][...,ids],rtol=2e-5,atol=2e-6)
        mask=torch.ones(new.vocab,dtype=torch.bool);mask[ids]=False
        for k in ('exp_avg','exp_avg_sq'):
            torch.testing.assert_close(o.state[m.emb.weight][k],p.state[n.emb.weight][k][ids],rtol=0,atol=0);self.assertEqual(int(p.state[n.emb.weight][k][mask].count_nonzero()),0)
        self.assertEqual(int(p.state[n.emb.weight]['step']),int(o.state[m.emb.weight]['step']))
