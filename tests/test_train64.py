import unittest
import torch
from budget11 import Config
from moe12 import MiniMoE
from train63 import deepen
from train64 import freeze_prefix,transfer,named_trainable,load
from dataclasses import asdict
class GrowthTests(unittest.TestCase):
    def test_transfer(self):
        torch.set_num_threads(2);torch.manual_seed(64);c=Config(2,32,4,2,48,259,4,2);m=MiniMoE(c,32);freeze_prefix(m,1)
        opt=torch.optim.AdamW([p for _,p in named_trainable(m)],lr=.01,foreach=False);x=torch.randint(0,259,(2,16));m(x)[0].square().mean().backward();opt.step();g,d=deepen(m,c,1);freeze_prefix(g,1);o=transfer(m,opt,g)
        self.assertEqual(len(o.state),len(opt.state));new=dict(named_trainable(g))
        for n,p in named_trainable(m):
            if p in opt.state:
                for k,v in opt.state[p].items():torch.testing.assert_close(v,o.state[new[n]][k],atol=0,rtol=0)
        self.assertTrue(all(p not in o.state for p in g.layers[-1].parameters()));torch.testing.assert_close(m(x)[0],g(x)[0]);self.assertEqual(o.param_groups[0]['lr'],.01)
    def test_restore(self):
        torch.manual_seed(64);c=Config(2,32,4,2,48,259,4,2);m=MiniMoE(c,32);freeze_prefix(m,1);names=named_trainable(m);o=torch.optim.AdamW([p for n,p in names],foreach=False);ck=dict(config=asdict(c),context=32,state=m.state_dict(),attention53=dict(kind='layerwise-recent-dyadic',blocks=[16,16]),optimizer=o.state_dict(),rng=torch.get_rng_state(),train64=dict(frozen_prefix=1,optimizer='name_mapped_trainable',names=[n for n,p in names]));g,opt,n=load(ck);self.assertEqual(n,1);self.assertIs(g.head.weight,g.emb.weight);self.assertTrue(all(not p.requires_grad for p in g.layers[0].parameters()));ck['train64']['names'].reverse()
        with self.assertRaises(ValueError):load(ck)
