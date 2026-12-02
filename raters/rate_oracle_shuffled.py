"""Control rating for the input extension: the perfect rating shuffled across windows.

Same keys and the same multiset of values as ratings/oracle_ratings.json, but each value is moved to another key
(a permutation with numpy default_rng(0)). The rating then has the perfect rater's values and no relation to the
window, so it tests whether a gain from the perfect rating as an input comes from its information or from the extra
input channel (report, Results and Analysis).
Writes ratings/oracle_shuffled_ratings.json. Usage: python raters/rate_oracle_shuffled.py
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
oracle = json.load(open(os.path.join(ROOT, "ratings", "oracle_ratings.json")))
keys = list(oracle)
values = np.random.default_rng(0).permutation([oracle[k] for k in keys])
json.dump({k: float(v) for k, v in zip(keys, values)}, open(os.path.join(ROOT, "ratings", "oracle_shuffled_ratings.json"), "w"))
print(f"{len(keys)} keys written")
