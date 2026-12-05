import io
import unittest
import torch
from model import Dense, UnicodeHybrid


class TrainingSmokeTest(unittest.TestCase):
    def test_optimizer_and_checkpoint_roundtrip(self):
        torch.manual_seed(909)
        t = UnicodeHybrid(['春', '天'], [])
        m = Dense(t.vocab, width=32, context=32, layers=2)
        ids = torch.tensor([t.encode('春天 Spring.', bos=True, eos=True)])
        x, y = ids[:, :-1], ids[:, 1:]
        before = m.emb.weight.detach().clone()
        optimizer = torch.optim.AdamW(m.parameters(), lr=0.003)
        for _ in range(3):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(m(x).flatten(0, 1), y.flatten())
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        self.assertFalse(torch.equal(before, m.emb.weight.detach()))
        self.assertIs(m.head.weight, m.emb.weight)
        data = io.BytesIO()
        torch.save(m.state_dict(), data)
        data.seek(0)
        clone = Dense(t.vocab, width=32, context=32, layers=2)
        clone.load_state_dict(torch.load(data, weights_only=True))
        with torch.no_grad():
            torch.testing.assert_close(m.eval()(x), clone.eval()(x))
