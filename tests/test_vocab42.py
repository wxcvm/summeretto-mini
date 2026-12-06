import unittest
from dataclasses import asdict
import torch
from budget11 import Config
from model import UnicodeHybrid
from moe12 import MiniMoE
from resume41 import update
from vocab42 import grow,migrate
class VocabularyTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2)
    def test_roundtrip(self):
        old=UnicodeHybrid(['记'],[]);new=grow(old,['record return record return']*12,280)
        self.assertGreater(new.vocab,old.vocab);self.assertEqual(new.bpe.merges,grow(old,['record return record return']*12,280).bpe.merges)
        for s in ('记录 return 123','a\n🙂','record'):self.assertEqual(new.decode(new.encode(s)),s)
    def test_no_padding(self):
        old=UnicodeHybrid([],[]);self.assertEqual(grow(old,['x'],4096).vocab,old.vocab)
        with self.assertRaises(ValueError):grow(old,['x'],100)
    def test_migration(self):
        torch.manual_seed(42);old=UnicodeHybrid(['记'],[]);new=grow(old,['record return record return']*12,280)
        c=Config(1,32,4,2,48,old.vocab,4,2);m=MiniMoE(c,16);o=torch.optim.AdamW(m.parameters(),foreach=False)
        update(m,o,[torch.randint(0,old.vocab,(17,))],42,0);m.eval()
        ck=dict(config=asdict(c),context=16,state=m.state_dict(),optimizer=o.state_dict(),rng=torch.get_rng_state());n,p,_,ids=migrate(ck,old,new);n.eval()
        self.assertIs(n.emb.weight,n.head.weight);x=torch.tensor([old.encode('record记',bos=True)])
        with torch.no_grad():torch.testing.assert_close(m(x)[0],n(ids[x])[0][...,ids],rtol=2e-5,atol=2e-6)
        mask=torch.ones(new.vocab,dtype=torch.bool);mask[ids]=False
        for k in ('exp_avg','exp_avg_sq'):
            torch.testing.assert_close(o.state[m.emb.weight][k],p.state[n.emb.weight][k][ids],rtol=0,atol=0);self.assertEqual(int(p.state[n.emb.weight][k][mask].count_nonzero()),0)
        update(n,p,[torch.randint(0,new.vocab,(17,))],42,1)
