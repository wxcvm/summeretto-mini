import unittest
from scale37 import config_for, TEST37, TRAIN36
from scale36 import meta_budget

class Scale37Tests(unittest.TestCase):
    def test_real_vocabulary_budget(self):
        cfg=config_for(312)
        self.assertEqual(cfg.vocab,312)
        self.assertGreater(meta_budget(cfg)['meta_params'],100_000_000)
    def test_holdout(self):
        self.assertFalse(set(TEST37)&set(TRAIN36))
