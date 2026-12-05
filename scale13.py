"""Planning-only candidate tiers. Never allocate full weights on a CPU runner."""
from budget11 import Config, MOE
import json

TIERS = {
    'dense_1b': Config(20,2048,16,4,6144,32768),
    'dense_3b': Config(28,3072,24,4,8704,32768),
    'dense_7b': Config(32,4096,32,8,14336,32768),
    'moe_10b': MOE,
}

if __name__ == '__main__':
    print(json.dumps({name:c.budget() for name,c in TIERS.items()},indent=2))
