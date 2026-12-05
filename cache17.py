"""Reference paged FP32 KV cache and blockwise exact causal softmax."""
import torch
from cache14 import rotate


class PagedCache:
    def __init__(self, model, page_size=128):
        if not isinstance(page_size, int) or page_size <= 0:
            raise ValueError('invalid page size')
        self.model = model
        self.page_size = page_size
        self.length = 0
        self.batch = None
        self.layers = [[] for _ in model.layers]
        self.valid = True

    def append(self, layer, k, v, offset):
        pages = self.layers[layer]
        pos = offset
        for start in range(0, k.size(-2), self.page_size):
            # Input chunks can cross page boundaries; fill the remaining space first.
            end = min(start+self.page_size, k.size(-2))
            j = start
            while j < end:
                if pos % self.page_size == 0:
                    shape = (*k.shape[:-2], self.page_size, k.size(-1))
                    pages.append((k.new_empty(shape), v.new_empty(shape)))
                slot = pos % self.page_size
                n = min(end-j, self.page_size-slot)
                a,b = pages[-1]
                a[...,slot:slot+n,:].copy_(k[...,j:j+n,:])
                b[...,slot:slot+n,:].copy_(v[...,j:j+n,:])
                pos += n; j += n

    def allocated_bytes(self):
        return sum(x.numel()*x.element_size() for pages in self.layers for pair in pages for x in pair)


def attend(q, pages, total, offset, page_size):
    b, h, n, d = q.shape
    kv = pages[0][0].size(1)
    q = q.float().reshape(b,kv,h//kv,n,d)
    maxima = torch.full((*q.shape[:-1],1), -torch.inf, device=q.device)
    denom = torch.zeros_like(maxima)
    accum = torch.zeros_like(q)
    query_pos = torch.arange(offset, offset+n, device=q.device)
    for i,(k,v) in enumerate(pages):
        start=i*page_size; count=min(page_size,total-start)
        k=k[...,:count,:].float().unsqueeze(2)
        v=v[...,:count,:].float().unsqueeze(2)
        scores=(q @ k.transpose(-1,-2)) * (d**-.5)
        allowed=torch.arange(start,start+count,device=q.device)[None,:] <= query_pos[:,None]
        scores=scores.masked_fill(~allowed,-torch.inf)
        new_max=torch.maximum(maxima,scores.amax(-1,keepdim=True))
        alpha=(maxima-new_max).exp()
        prob=(scores-new_max).exp()
        accum=accum*alpha+prob@v
        denom=denom*alpha+prob.sum(-1,keepdim=True)
        maxima=new_max
    return (accum/denom).reshape(b,h,n,d)


@torch.inference_mode()
def forward_paged(model, ids, cache=None, page_size=128):
    if model.training or model.emb.weight.dtype != torch.float32:
        raise ValueError('reference implementation requires eval FP32 model')
    if ids.ndim!=2 or not ids.size(0) or not ids.size(1):
        raise ValueError('expected nonempty [batch, sequence]')
    if cache is None: cache=PagedCache(model,page_size)
    if not cache.valid or cache.model is not model or cache.page_size!=page_size:
        raise ValueError('incompatible cache')
    b,n=ids.shape; offset=cache.length; total=offset+n
    if total>model.context or cache.batch not in (None,b):
        raise ValueError('context limit or batch mismatch')
    x=model.emb(ids)
    if offset and cache.layers[0][0][0].device != x.device:
        raise ValueError('cache device mismatch')
    cache.valid=False  # failed mutation must not be reused
    for i,layer in enumerate(model.layers):
        a=layer.attn; h=layer.n1(x)
        q=rotate(a.q(h).view(b,n,a.h,a.d).transpose(1,2),offset)
        k=rotate(a.k(h).view(b,n,a.kv,a.d).transpose(1,2),offset)
        v=a.v(h).view(b,n,a.kv,a.d).transpose(1,2)
        cache.append(i,k,v,offset)
        z=attend(q,cache.layers[i],total,offset,page_size)
        x=x+a.o(z.transpose(1,2).reshape(b,n,-1))
        z,_,_=layer.moe(layer.n2(x)); x=x+z
    logits=model.head(model.norm(x))
    cache.length=total; cache.batch=b; cache.valid=True
    return logits,cache
