"""Small executable RoPE/GQA/SwiGLU sparse MoE prototype; no KV cache."""
import torch
from torch import nn
from torch.nn import functional as F
from budget11 import Config


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h, self.kv, self.d = c.heads, c.kv_heads, c.width // c.heads
        if self.d % 2: raise ValueError('RoPE requires even head dimension')
        self.q = nn.Linear(c.width, c.width, bias=False)
        self.k = nn.Linear(c.width, self.kv*self.d, bias=False)
        self.v = nn.Linear(c.width, self.kv*self.d, bias=False)
        self.o = nn.Linear(c.width, c.width, bias=False)

    def rope(self, x):
        freq = 10000.0 ** (-torch.arange(0, self.d, 2, device=x.device, dtype=torch.float32)/self.d)
        ang = torch.arange(x.size(-2), device=x.device, dtype=torch.float32)[:, None]*freq
        a,b = x[...,::2],x[...,1::2]
        cos,sin = ang.cos().to(x.dtype),ang.sin().to(x.dtype)
        return torch.stack((a*cos-b*sin,a*sin+b*cos),dim=-1).flatten(-2)

    def forward(self, x):
        b,n,d=x.shape
        q=self.rope(self.q(x).view(b,n,self.h,self.d).transpose(1,2))
        k=self.rope(self.k(x).view(b,n,self.kv,self.d).transpose(1,2))
        v=self.v(x).view(b,n,self.kv,self.d).transpose(1,2)
        k=k.repeat_interleave(self.h//self.kv,dim=1)
        v=v.repeat_interleave(self.h//self.kv,dim=1)
        z=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        return self.o(z.transpose(1,2).reshape(b,n,d))


class Expert(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.gate=nn.Linear(c.width,c.ffn,bias=False)
        self.up=nn.Linear(c.width,c.ffn,bias=False)
        self.down=nn.Linear(c.ffn,c.width,bias=False)
    def forward(self,x):
        return self.down(F.silu(self.gate(x))*self.up(x))


class SparseMoE(nn.Module):
    def __init__(self,c):
        super().__init__(); self.k=c.top_k; self.e=c.experts
        self.router=nn.Linear(c.width,c.experts,bias=False) if self.e>1 else None
        self.experts=nn.ModuleList([Expert(c) for _ in range(self.e)])
    def forward(self,x):
        flat=x.reshape(-1,x.size(-1))
        if self.router is None:
            return self.experts[0](x),x.new_zeros(()),torch.ones(1,device=x.device)
        p=self.router(flat).float().softmax(-1)
        weights,ids=p.topk(self.k,dim=-1)
        weights=(weights/weights.sum(-1,keepdim=True)).to(flat.dtype)
        out=torch.zeros_like(flat)
        for j,expert in enumerate(self.experts):
            token,slot=torch.where(ids==j)
            if token.numel():
                out=out.index_add(0,token,expert(flat[token])*weights[token,slot,None])
        load=F.one_hot(ids,self.e).float().mean((0,1))
        aux=self.e*(load.detach()*p.mean(0)).sum()
        return out.reshape_as(x),aux,load


class Block(nn.Module):
    def __init__(self,c):
        super().__init__(); self.n1=nn.RMSNorm(c.width); self.n2=nn.RMSNorm(c.width)
        self.attn=Attention(c); self.moe=SparseMoE(c)
    def forward(self,x):
        x=x+self.attn(self.n1(x)); z,aux,load=self.moe(self.n2(x))
        return x+z,aux,load


class MiniMoE(nn.Module):
    def __init__(self,c,context=128):
        super().__init__(); c.budget(context); self.context=context
        self.emb=nn.Embedding(c.vocab,c.width)
        self.layers=nn.ModuleList([Block(c) for _ in range(c.layers)])
        self.norm=nn.RMSNorm(c.width); self.head=nn.Linear(c.width,c.vocab,bias=False)
        self.head.weight=self.emb.weight
        self.apply(self.init_weights)
    @staticmethod
    def init_weights(m):
        if isinstance(m,(nn.Linear,nn.Embedding)): nn.init.normal_(m.weight,std=.02)
    def forward(self,ids):
        if ids.ndim!=2 or not 0<ids.size(1)<=self.context: raise ValueError('invalid context length')
        x=self.emb(ids); aux=[]; load=[]
        for layer in self.layers:
            x,a,l=layer(x);aux.append(a);load.append(l)
        return self.head(self.norm(x)),torch.stack(aux).mean(),torch.stack(load)
