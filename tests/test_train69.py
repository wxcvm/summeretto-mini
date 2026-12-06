import unittest
import torch
from model import UnicodeHybrid
from train69 import grow_rows,migrate_embedding
from dataclasses import asdict
from budget11 import Config
class VocabMigrationTests(unittest.TestCase):
    def test_rows(self):
        a=UnicodeHybrid(['中'],[]);b=UnicodeHybrid(['中','文'],[(100,101)])
        w=torch.arange(a.vocab*4,dtype=torch.float32).reshape(a.vocab,4);v,ids=grow_rows(w,a,b)
        torch.testing.assert_close(v[ids],w);torch.testing.assert_close(v[a.offset],(w[100]+w[101])/2)
        torch.testing.assert_close(v[b.ids['文']],w[a.encode('文')].mean(0))
        self.assertEqual(a.decode(a.encode('中ab文')),b.decode(b.encode('中ab文')))
    def test_named_slot(self):
        a=UnicodeHybrid(['中'],[]);b=UnicodeHybrid(['中'],[(100,101)])
        w=torch.randn(a.vocab,4);mom=torch.ones_like(w);ck=dict(config=asdict(Config(1,4,1,1,8,a.vocab)),state={'emb.weight':w,'head.weight':w},optimizer={'param_groups':[{'params':[4,9]}],'state':{9:{'exp_avg':mom,'exp_avg_sq':mom*2},4:{'step':torch.tensor(3.)}}},train64={'names':['other','emb.weight']},train68={'next_step':12})
        m,ids=migrate_embedding(ck,a,b);self.assertNotIn('train68',m);self.assertEqual(ck['config']['vocab'],a.vocab);self.assertEqual(m['config']['vocab'],b.vocab)
        self.assertIs(m['state']['head.weight'],m['state']['emb.weight']);v=m['optimizer']['state'][9]['exp_avg'];torch.testing.assert_close(v[ids],mom);self.assertEqual(v[a.offset].abs().sum().item(),0);self.assertIs(m['optimizer']['state'][4],ck['optimizer']['state'][4])
