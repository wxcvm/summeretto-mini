# Sprint 08 — diagnostic, not training

Both checkpoints loaded with weights_only=True. Independent parameters: 1,235,456; context: 192 tokens. New synthetic prompts use first operands 31–40 for symbolic arithmetic and 41–50 for Chinese subtraction word problems, outside Sprint 07's training/validation/test operand ranges. Four shuffled numeric answer choices, scored by mean conditional log probability including newline and EOS; free generation uses the existing UTF-8 constrained greedy decoder with a 12-token budget.

| Metric | Sprint 05 | Sprint 07 |
|---|---:|---:|
| Symbolic choice accuracy | 8/40 | 10/40 |
| Chinese word problem choice accuracy | 4/20 | 4/20 |
| Total choice accuracy | 12/60 | 14/60 |
| Free generation exact | 0/60 | 0/60 |
| UTF-8 valid | 60/60 | 60/60 |

Uniform random choice expectation: 15/60. This small test does not demonstrate above-chance performance or reliable arithmetic ability. No new optimizer steps, no new weights. Retain Sprint 05. Choice ranking is not independent free-form reasoning; answer choices include near misses and the scoring method can favor tokenization or termination patterns. The historical corpus was not exhaustively audited for semantic overlaps.

Reproduce with:
```sh
python probe08.py --base checkpoints/sprint05.pt --candidate checkpoints/sprint07.pt --out outputs/sprint08.json
```
Create the outputs directory first. Checkpoints are not distributed in this repository.

Baseline SHA-256: a95d3de2d814931387f36c8731785d99a7a467906e163dea85ac2775666efa21
Candidate SHA-256: 77c541714e395421b8e4d9b0712d8b6039223df00cf99788dec7dbea67e566a2

Next: prioritize broader, provenance-reviewed pretraining data and a capacity-controlled comparison instead of another arithmetic-only tuning run.
