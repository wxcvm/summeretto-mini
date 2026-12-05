"""Parameter and memory planning only; no allocation of real model weights."""
from dataclasses import dataclass, asdict
import json

@dataclass(frozen=True)
class Config:
    layers: int
    width: int
    heads: int
    kv_heads: int
    ffn: int
    vocab: int
    experts: int = 1
    top_k: int = 1

    def budget(self, context=262144):
        if min(self.layers,self.width,self.heads,self.kv_heads,self.ffn,self.vocab,self.experts,self.top_k,context) <= 0 or self.width % self.heads or self.heads % self.kv_heads or self.top_k > self.experts:
            raise ValueError('invalid model configuration')
        d=self.width; k=d//self.heads*self.kv_heads
        attn=2*d*d+2*d*k
        expert=3*d*self.ffn
        router=d*self.experts if self.experts>1 else 0
        shared=attn+2*d+router
        embedding=self.vocab*d+d
        total=embedding+self.layers*(shared+self.experts*expert)
        active=embedding+self.layers*(shared+self.top_k*expert)
        return dict(config=asdict(self),total_params=total,active_params_convention=active,
                    weight_int4_GiB=total/2/2**30,weight_bf16_GiB=2*total/2**30,
                    adamw_16_bytes_per_param_GiB=16*total/2**30,
                    kv_bf16_GiB={str(n):2*self.layers*k*n*2/2**30 for n in sorted({4096,32768,context})})

DENSE=Config(40,4096,32,8,16384,32768)
MOE=Config(28,4096,32,8,3072,32768,8,2)

if __name__=='__main__':
    print(json.dumps({'dense':DENSE.budget(),'moe':MOE.budget()},indent=2))
