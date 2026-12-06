import unittest
from train57 import snippets,TRAIN,HELD
from model import UnicodeHybrid
from train43 import tokenizer_growth
class Sprint57Tests(unittest.TestCase):
    def test_disjoint(self):
        self.assertFalse(set(TRAIN)&set(HELD))
        self.assertEqual(snippets('a'*64+' '*64,64),['a'*64])
    def test_tokenizer(self):
        old=UnicodeHybrid([],[]);new=tokenizer_growth(old,['return return record record']*10,['计算计算']*5,280)
        self.assertEqual(new.decode(new.encode('计算 record 未见🙂')),'计算 record 未见🙂')
        self.assertEqual(new.bpe.merges[:len(old.bpe.merges)],old.bpe.merges)
        self.assertGreater(new.vocab,old.vocab)
