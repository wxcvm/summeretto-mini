import unittest
import torch
from torch import nn
from budget11 import Config, DENSE, MOE

class BudgetTests(unittest.TestCase):
    def test_exact_counts(self):
        for c in (DENSE,MOE,Config(2,32,4,2,64,128)):
            d=c.width; k=d//c.heads*c.kv_heads
            root=nn.Module(); root.emb=nn.Embedding(c.vocab,d,device='meta'); root.final=nn.Parameter(torch.empty(d,device='meta'))
            root.layers=nn.ModuleList()
            for _ in range(c.layers):
                items=[nn.Linear(d,d,bias=False,device='meta') for _ in range(2)]+[nn.Linear(d,k,bias=False,device='meta') for _ in range(2)]
                items += [nn.RMSNorm(d,device='meta') for _ in range(2)]
                if c.experts>1: items.append(nn.Linear(d,c.experts,bias=False,device='meta'))
                for _ in range(c.experts):
                    items += [nn.Linear(d,c.ffn,bias=False,device='meta') for _ in range(2)]+[nn.Linear(c.ffn,d,bias=False,device='meta')]
                root.layers.append(nn.ModuleList(items))
            self.assertEqual(sum(p.numel() for p in root.parameters()),c.budget()['total_params'])
    def test_active(self):
        self.assertEqual(DENSE.budget()['active_params_convention'],DENSE.budget()['total_params'])
        self.assertLess(MOE.budget()['active_params_convention'],MOE.budget()['total_params'])
    def test_invalid(self):
        with self.assertRaises(ValueError): Config(1,32,4,3,64,128).budget()
    def test_kv_linear(self):
        b=MOE.budget()['kv_bf16_GiB']; self.assertEqual(b['32768'],8*b['4096']); self.assertEqual(b['262144'],8*b['32768'])
