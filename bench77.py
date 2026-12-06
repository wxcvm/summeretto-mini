"""Pinned open-weight model smoke test; no paid API or tool answers."""
import argparse
import hashlib
import json
import random
import tempfile
import time
import unicodedata
from pathlib import Path

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
WEIGHT_SHA = 'fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe'
FILES = ['config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'model.safetensors', 'LICENSE']


def verify(path, expected=WEIGHT_SHA):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError('weight SHA256 mismatch')
    return h.hexdigest()


def score(answer, expected):
    return unicodedata.normalize('NFKC', answer).strip() == expected


def evaluate(generate):
    from memory75 import FastMemory
    from memory74 import CharHash
    rows = []
    def run(group, prompt, expected, sources=()):
        tick = time.perf_counter()
        answer = generate(prompt)
        if not isinstance(answer, str):
            raise TypeError('generator must return text')
        rows.append(dict(group=group, prompt=prompt, expected=expected,
                         answer=answer, correct=score(answer, expected),
                         sources=list(sources), seconds=time.perf_counter()-tick))
    r = random.Random(7701)
    for _ in range(8):
        a,b = r.randrange(10,100),r.randrange(10,100)
        run('arithmetic', f'只输出数字，不要解释：{a}+{b}=', str(a+b))
    with tempfile.TemporaryDirectory() as d:
        m = FastMemory(Path(d)/'notes.db', CharHash())
        try:
            names = ['青岚档案','白榆档案','云杉档案','赤松档案','星河档案','雨竹档案','晨雾档案','海棠档案']
            codes = r.sample(range(100000,999999), len(names))
            for name,code in zip(names,codes):
                m.remember('synthetic', name, f'{name}的校验码是{code}。')
            for name,code in zip(names,codes):
                prompt = f'{name}的校验码是多少？只输出数字。'
                run('no_context', prompt, str(code))
                hits = m.search('synthetic',name,1)
                context = '\n'.join(h.text for h in hits)
                run('retrieved_context', f'参考资料：\n{context}\n问题：{prompt}', str(code), [h.key for h in hits])
        finally:
            m.close()
    summary = {group: {'correct':sum(x['correct'] for x in rows if x['group']==group),
                       'total':sum(x['group']==group for x in rows)}
               for group in ('arithmetic','no_context','retrieved_context')}
    return {'summary':summary,'rows':rows}


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--offline',action='store_true');p.add_argument('--threads',type=int,default=2,choices=range(1,9));a=p.parse_args()
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(a.threads);torch.manual_seed(7701)
    path=Path(snapshot_download(MODEL,revision=REVISION,allow_patterns=FILES,local_files_only=a.offline))
    digest=verify(path/'model.safetensors')
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval()
    def generate(prompt):
        rendered=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
        x=tok(rendered,return_tensors='pt',add_special_tokens=False)
        with torch.inference_mode():
            y=model.generate(**x,do_sample=False,max_new_tokens=24,pad_token_id=tok.eos_token_id)
        return tok.decode(y[0,x['input_ids'].shape[1]:],skip_special_tokens=True)
    result=evaluate(generate)
    result.update(model=MODEL,revision=REVISION,weight_sha256=digest,parameters=sum(p.numel() for p in model.parameters()),torch=str(torch.__version__),transformers=transformers.__version__,device='cpu',threads=a.threads,source='pretrained-model-only')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix(a.out.suffix+'.tmp');tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(a.out)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
