"""Saved Llama-3.2-3B ratings for every A1 window, through the paper's prompt with the prefill fix, so runs can use
--prompt cache --rater llama-prefill without loading the model.

Windows and keys are built exactly as oracle_ratings.py does: env.py's per-series min-max scaling (float32), the
2-decimal rounding compute_potential applies, then the z-scored prompt text (the cache key run.py looks up).
Rating = the base model's greedy answer to llm_shaping._build_prompt(text) + ' -> {"severity":' (5 new tokens), the
same as run.py --prompt prefill, parsed as the first number and clamped to [0, 1] by the paper's parser.
Keys with no number in the answer are stored as null (run.py then falls back to the z-score, as the paper does).
Batched with left padding (greedy decoding, so batching does not change the answer except for fp16 round-off).
Resumable: writes ratings/llama_prefill_ratings.json every 2,000 keys.
Usage: python raters/rate_llama.py [--batch 32] [--limit N]
"""
import argparse, glob, json, os, re, sys, time
import numpy as np, pandas as pd, sklearn.preprocessing
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); REPO = os.path.join(ROOT, "upstream")
ap = argparse.ArgumentParser(); ap.add_argument("--batch", type=int, default=32); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
os.environ["OPENAI_API_KEY"] = "placeholder-not-used"; os.environ["LLM_CHOICE"] = "none"
sys.path.insert(0, REPO)
import llm_shaping as L
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

OUT = os.path.join(ROOT, "ratings", "llama_prefill_ratings.json")
files = sorted(glob.glob(os.path.join(REPO, "ydata-labeled-time-series-anomalies-v1_0", "A1Benchmark", "real_*.csv")))
keys = {}
for f in files:
    ts = pd.read_csv(f, usecols=[1, 2], header=0, names=["value", "anomaly"]).astype(np.float32)
    v = sklearn.preprocessing.MinMaxScaler().fit_transform(ts[["value"]]).ravel()
    for k in range(len(v) - 25 + 1):
        w = tuple(round(float(x), L.ROUND_DIGITS) for x in v[k:k + 25])
        txt = ", ".join(f"{z:.2f}" for z in L._normalize_for_prompt(w))
        keys.setdefault(txt, None)
todo_all = list(keys)
done = json.load(open(OUT)) if os.path.exists(OUT) else {}
todo = [k for k in todo_all if k not in done]
if a.limit: todo = todo[:a.limit]
print(f"{len(todo_all)} distinct keys, {len(done)} done, {len(todo)} to rate", flush=True)

path = os.path.join(ROOT, "home", "llama-models", "Llama-3.2-3B")
tok = AutoTokenizer.from_pretrained(path); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
mdl = AutoModelForCausalLM.from_pretrained(path, device_map="cuda", torch_dtype=torch.float16); mdl.eval()
num = re.compile(r"[-+]?\d*\.?\d+")
t0 = time.time()
for i in range(0, len(todo), a.batch):
    chunk = todo[i:i + a.batch]
    prompts = [L._build_prompt(k) + ' -> {"severity":' for k in chunk]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        out = mdl.generate(**enc, max_new_tokens=5, do_sample=False, temperature=None, top_p=None,
                           pad_token_id=tok.eos_token_id)
    for k, row in zip(chunk, out[:, enc["input_ids"].shape[1]:]):
        m = num.search(tok.decode(row, skip_special_tokens=True))
        done[k] = L._parse_severity('{"severity": %s}' % m.group()) if m else None
    if (i // a.batch) % max(1, 2000 // a.batch) == 0 or i + a.batch >= len(todo):
        json.dump(done, open(OUT + ".tmp", "w")); os.replace(OUT + ".tmp", OUT)
        el = time.time() - t0; n = i + len(chunk)
        print(f"{n}/{len(todo)} rated, {el/60:.1f} min, eta {el/n*(len(todo)-n)/60:.0f} min", flush=True)
vals = [v for v in done.values() if v is not None]
print(f"done: {len(done)} keys, {len(vals)} numeric, distinct values {len(set(vals))}, "
      f"share 0.95: {sum(v == 0.95 for v in vals)/max(len(vals),1):.2f}", flush=True)
