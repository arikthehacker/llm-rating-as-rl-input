"""The paper's z-score fallback (llm_shaping._heuristic_phi) for every A1 window, saved under the same key the rating
caches use (the z-scored prompt text of the rounded window, built exactly as oracle_ratings.py builds it), so runs can
use --prompt cache --rater zscore without loading Llama. This is what the published code actually feeds the agent,
because Llama returns empty answers through the published prompt (report, Core Reproduction).
Writes ratings/zscore_ratings.json. Usage: python raters/rate_zscore.py
"""
import glob, json, os, sys
import numpy as np, pandas as pd, sklearn.preprocessing
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); REPO = os.path.join(ROOT, "upstream")
os.environ["OPENAI_API_KEY"] = "placeholder-not-used"; os.environ["LLM_CHOICE"] = "none"
sys.path.insert(0, REPO)
import llm_shaping as L
out, clash = {}, 0
for f in sorted(glob.glob(os.path.join(REPO, "ydata-labeled-time-series-anomalies-v1_0", "A1Benchmark", "real_*.csv"))):
    ts = pd.read_csv(f, usecols=[1, 2], header=0, names=["value", "anomaly"]).astype(np.float32)
    v = sklearn.preprocessing.MinMaxScaler().fit_transform(ts[["value"]]).ravel()
    for k in range(len(v) - 25 + 1):
        w = tuple(round(float(x), L.ROUND_DIGITS) for x in v[k:k + 25])
        key = ", ".join(f"{z:.2f}" for z in L._normalize_for_prompt(w))
        phi = float(L._heuristic_phi(w))
        if key in out and abs(out[key] - phi) > 1e-6:
            clash += 1
        out.setdefault(key, phi)
json.dump(out, open(os.path.join(ROOT, "ratings", "zscore_ratings.json"), "w"))
print(f"{len(out)} keys written; {clash} keys whose windows give different z-score values (first kept)")
