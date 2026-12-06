import unittest
import torch
from budget11 import Config
from moe12 import MiniMoE
from train50 import install,selected,restore
from train52 import schedule

class AblationTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(schedule(12),[256,512,128,512]*3)
        self.assertEqual(sum(schedule(12))*10,42240)
    def test_block_restore(self):
        torch.set_num_threads(2);torch.manual_seed(52)
        m=MiniMoE(Config(1,32,4,2,48,259),64).eval();x=torch.randint(0,259,(1,48));p=torch.tensor([47])
        install(m,24);z,_=selected(m,x,p)
        install(m,8);restore(m,{'attention50':{'kind':'recent-dyadic','block':24}});q,_=selected(m,x,p)
        torch.testing.assert_close(z,q)
