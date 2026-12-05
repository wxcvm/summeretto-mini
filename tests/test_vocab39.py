import unittest
from dataclasses import asdict
import torch
from model import UnicodeHybrid
from budget11 import Config
from moe12 import MiniMoE
from vocab39 import extend, mapping, migrate, TRAIN39, TEST39

class VocabularyTests(unittest.TestCase):
    def test_roundtrip_and_prefix(self):
        old=UnicodeHybrid(['记','录'],[(100,101)])
        new=extend(old,['record record return return 12 34']*12,280)
        self.assertGreater(new.vocab,old.vocab)
        self.assertEqual(old.bpe.merges,new.bpe.merges[:1])
        for text in ('record 123 记录','未见🙂','a\n  b'):
            self.assertEqual(new.decode(new.encode(text)),text)
        self.assertEqual(old.encode('123'),new.encode('123'))
    def test_migrate_logits(self):
        old=UnicodeHybrid(['记','录'],[]);new=extend(old,['record return record return']*10,280)
        c=Config(1,32,4,2,48,old.vocab);m=MiniMoE(c,32).eval()
        n,c2=migrate(dict(config=asdict(c),context=32,state=m.state_dict()),old,new);n.eval()
        self.assertIs(n.emb.weight,n.head.weight)
        self.assertEqual(c2.vocab,new.vocab)
        x=torch.tensor([old.encode('record 记录',bos=True)]);ids=mapping(old,new)
        with torch.no_grad():torch.testing.assert_close(m(x)[0],n(ids[x])[0][...,ids],atol=2e-6,rtol=2e-5)
    def test_split(self):
        self.assertFalse(set(TRAIN39)&set(TEST39))
