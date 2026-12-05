import io
import unittest
import torch
from budget11 import Config
from moe12 import MiniMoE, SparseMoE

C=Config(2,64,4,1,48,259,8,2)

class MoETests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1212); self.m=MiniMoE(C,32)
    def test_counts_and_tying(self):
        self.assertEqual(sum(p.numel() for p in self.m.parameters()),C.budget()['total_params'])
        self.assertIs(self.m.emb.weight,self.m.head.weight)
    def test_causal(self):
        self.m.eval()
        with torch.no_grad():
            a=self.m(torch.tensor([[1,2,3,4]]))[0]; b=self.m(torch.tensor([[1,2,8,9]]))[0]
        torch.testing.assert_close(a[:,:2],b[:,:2])
    def test_sparse_dispatch(self):
        s=SparseMoE(C); x=torch.randn(2,11,64); calls=[]
        hooks=[e.register_forward_hook(lambda m,i,o:calls.append(i[0].size(0))) for e in s.experts]
        y,aux,load=s(x)
        for h in hooks:h.remove()
        self.assertEqual(y.shape,x.shape); self.assertEqual(sum(calls),2*11*C.top_k)
        torch.testing.assert_close(load.sum(),torch.tensor(1.)); self.assertTrue(torch.isfinite(aux))
    def test_update_reload(self):
        x=torch.randint(0,C.vocab,(4,24)); old=self.m.layers[0].moe.router.weight.detach().clone()
        opt=torch.optim.AdamW(self.m.parameters(),lr=.001)
        z,a,_=self.m(x[:,:-1]); loss=torch.nn.functional.cross_entropy(z.flatten(0,1),x[:,1:].flatten())+.01*a
        opt.zero_grad();loss.backward();opt.step()
        self.assertFalse(torch.equal(old,self.m.layers[0].moe.router.weight))
        f=io.BytesIO();torch.save(self.m.state_dict(),f);f.seek(0)
        clone=MiniMoE(C,32);clone.load_state_dict(torch.load(f,weights_only=True))
        torch.testing.assert_close(self.m(x)[0],clone(x)[0])
    def test_context(self):
        with self.assertRaises(ValueError):self.m(torch.ones(1,33,dtype=torch.long))
