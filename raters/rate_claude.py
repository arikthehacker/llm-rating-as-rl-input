"""Rate every window the training runs so far asked about (union of runs/*/exp/llm_potentials.csv) with Claude,
using the paper's own instructions, guidelines and examples and the paper's z-scoring, through the claude command-line
tool. Answers vary between calls, so a new file will not match the one used in the report exactly. The cache is
keyed by the z-scored sequence text the paper's code puts in its prompt, so a
training run can look each rating up by its prompt. Resumable: ratings/claude_<model>_ratings.json is rewritten
after every batch.
Usage: python raters/rate_claude.py --model haiku [--workers 3] [--batch 50]
"""
import argparse, csv, glob, json, os, random, re, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); REPO = os.path.join(ROOT, "upstream")
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="haiku")
ap.add_argument("--workers", type=int, default=3); ap.add_argument("--batch", type=int, default=50)
ap.add_argument("--extra", default="", help="extra llm_potentials.csv glob to include")
ap.add_argument("--all-windows", action="store_true")
ap.add_argument("--keys-file", default="", help="JSON list of keys to rate (instead of the union of run windows)")
a = ap.parse_args()
os.environ["OPENAI_API_KEY"] = "placeholder-not-used"; os.environ["LLM_CHOICE"] = "none"
sys.path.insert(0, REPO)
import llm_shaping as L

def key_of(window):            # exactly the text compute_potential puts after "Sequence: ["
    return ", ".join(f"{v:.2f}" for v in L._normalize_for_prompt(window))

keys = set()
if a.keys_file:
    keys.update(json.load(open(a.keys_file)))
if a.all_windows:          # every distinct training-style window of every A1 series (keys made by oracle_ratings.py)
    keys.update(json.load(open(os.path.join(ROOT, "ratings", "oracle_ratings.json"))).keys())
for f in ([] if a.keys_file else glob.glob(os.path.join(ROOT, "runs", "*", "exp", "llm_potentials.csv"))) + (glob.glob(a.extra) if a.extra else []):
    for row in list(csv.reader(open(f)))[1:]:
        if row and row[0].strip(): keys.add(key_of(tuple(float(x) for x in re.split(r"[ ,]+", row[0].strip()))))
out_path = os.path.join(ROOT, "ratings", f"claude_{a.model}_ratings.json")
cache = json.load(open(out_path)) if os.path.exists(out_path) else {}
todo = sorted(k for k in keys if k not in cache); random.Random(0).shuffle(todo)
print(f"windows: {len(keys)}, already rated: {len(keys) - len(todo)}, to rate: {len(todo)}", flush=True)

header = L._build_prompt("X").rsplit("Sequence:", 1)[0]
def prompt_for(batch):
    seqs = "\n".join(f"{i + 1}. [{k}]" for i, k in enumerate(batch))
    return (header + f"\nScore each of the following {len(batch)} sequences independently.\n"
            f"Return ONLY a JSON array of {len(batch)} severities, in the same order, and nothing else.\n\n" + seqs)

lock = threading.Lock(); done = [0]; t0 = time.time()
def work(batch):
    for attempt in range(4):
        r = subprocess.run(["claude", "-p", "--model", a.model, "--tools", "", "--no-session-persistence",
                            "--output-format", "text"], input=prompt_for(batch), capture_output=True, text=True,
                           encoding="utf-8", timeout=900, cwd=os.path.join(ROOT, "home"), shell=(os.name == "nt"))
        raw = r.stdout.strip()
        try:
            s, e = raw.find("["), raw.find("]", raw.find("[")) + 1
            arr = json.loads(raw[s:e])
            if len(arr) != len(batch): raise ValueError(f"{len(arr)} of {len(batch)}")
            vals = [L._clamp01(float(x)) for x in arr]
            break
        except Exception as ex:
            if attempt == 3:
                print(f"batch failed: {ex}; {raw[:120]!r}", flush=True); return
    with lock:
        cache.update(dict(zip(batch, vals))); done[0] += len(batch)
        json.dump(cache, open(out_path + ".tmp", "w")); os.replace(out_path + ".tmp", out_path)
        el = time.time() - t0
        print(f"{done[0]}/{len(todo)} rated, {el/60:.1f} min, ~{el/done[0]*(len(todo)-done[0])/60:.0f} min left", flush=True)

batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(work, batches))
print(f"finished: {len(cache)} ratings in {out_path}", flush=True)
