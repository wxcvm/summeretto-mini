# Sprint 32 — length hint and digit-only diagnostic

Base SHA256 42a865ad53a11442f7f7983dabec808155eaf4ebd2b46e9845a6ee0b09b29fbb (Sprint 31 weighted candidate), 10,287,168 parameters, context 48. CPU, two threads. Two arms, 16 AdamW updates each, lr .0005, seeds 3232/3233. Per arm 512 supervised targets and 2304 replay targets. Same numeric sampling, EOS coefficient .5; explicit prefix 2| in length-hint arm only, not a new embedding. Six comparison and two copying examples plus four prior-task examples per step. 16 fresh unordered pairs excluded from Sprint 25/27/28/29/30 evaluation pairs and disjoint from eligible comparison training pairs; both orders and both operators give 64 correlated queries per format.

| Metric | Base raw | Control raw | Hint arm, hinted |
|---|---:|---:|---:|
| Free exact /64 | 0 | 0 | 0 |
| Two digit-only exact /64 | 0 | 2 | 2 |
| Premature EOS /64 | 64 | 63 | 56 |
| Second digit given true first, digit-only /64 | 10 | 9 | 4 |
| Prior exact /90 | 81 | 72 | 70 |
| zh loss | .827068 | .812578 | .851624 |
| en loss | 1.694170 | 1.590947 | 1.626056 |
| code loss | .925118 | .865167 | .893818 |

Base hinted free/digit-only exact 0/64 each, premature EOS 64/64. Hinted candidate tested without hint: free and digit-only exact both 0/64, premature EOS 64/64. Constrained decoding knows the target length and restricts all outputs to digit tokens; does not demonstrate unrestricted generation. Low second-digit accuracy given correct first digit indicates that EOS is not the sole failure. No candidate promoted. Both reloaded with matching logits; 90/90 local tests passed. Single seed, small synthetic task, reused prior development benchmark and synthetic retention corpus. No 3B or 256K claim.

Reproduce: python train32.py --checkpoint PATH_TO_SPRINT31_WEIGHTED --out outputs/sprint32 --steps 16

Control SHA256 d36d38fa9af947e9757b5ba30b8d7233c75f65cd0fdc3d0d4fc3ffe13566de30
Hint SHA256 c42f7ce6e2b5c8897d9295ee76c806c722df51820737a94f3a5250407c65ca9f

Weights remain local. Next: broader training corpus and explicit numerical task decomposition, with comparison against deterministic arithmetic tools separately.
