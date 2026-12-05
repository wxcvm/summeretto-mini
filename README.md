# Summeretto Mini

独立实验语言模型研究项目，历史内部代号 GPT-6.2 Mini。与 OpenAI 无官方关联。

## Current status / 当前进度

Research only. v5.0 is a target, not a released model.
- Sprint 05 experimental baseline: 6 Transformer layers, 1,235,456 independent parameters, 192-token context.
- Sprint 06 arithmetic candidate: not accepted; retain Sprint 05.
- 7B logical mainline and 256K context are research targets, not demonstrated by this repository.
- No claim of outperforming community models.

## Reproduce
Python 3.11+, PyTorch 2.10.0 (original CPU environment).

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python experiment.py --base checkpoints/sprint05.pt --out outputs/sprint06 --steps 40
```

The checkpoint is not hosted here. Use the trusted local checkpoint from the original experiment package. Never load untrusted weights. Data and checkpoint provenance require further review. No open-source license is granted at this stage.

See the Sprint 06 report for measured results and limitations. We do not treat prediction loss as task accuracy.
