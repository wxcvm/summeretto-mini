import unittest
import torch
from moe12 import MiniMoE
from scale13 import TIERS

class ScaleTests(unittest.TestCase):
    def test_actual_meta_parameter_counts(self):
        for name,c in TIERS.items():
            with self.subTest(name=name), torch.device('meta'):
                m=MiniMoE(c,context=8192)
                self.assertEqual(sum(p.numel() for p in m.parameters()),c.budget()['total_params'])
                self.assertTrue(all(p.is_meta for p in m.parameters()))
    def test_dense_3b_target(self):
        b=TIERS['dense_3b'].budget()
        self.assertTrue(2.8e9 < b['total_params'] < 3.2e9)
        self.assertEqual(b['active_params_convention'],b['total_params'])
        self.assertEqual(b['kv_bf16_GiB']['262144'],14.)
