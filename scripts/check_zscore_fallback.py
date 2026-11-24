"""For each run, compare every rating the paper's code logged (exp/llm_potentials.csv, written by myasp-A1.py
lines 881-884 from llm_logs) with the paper's own z-score fallback, llm_shaping._heuristic_phi, recomputed from the
logged window. If they match on every row, every rating in that run came from the fallback.

Usage: python scripts/check_zscore_fallback.py runs/<run1> [runs/<run2> ...]
"""
import os, sys, csv
os.environ["OPENAI_API_KEY"] = "x"; os.environ["LLM_CHOICE"] = "none"   # import without loading a model
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "upstream"))
from llm_shaping import _heuristic_phi

for run in sys.argv[1:]:
    path = os.path.join(run, "exp", "llm_potentials.csv")
    rows = match = 0
    with open(path) as f:
        for r in csv.DictReader(f):
            window = [float(x) for x in r["window"].split()]
            rows += 1
            match += abs(_heuristic_phi(window) - float(r["phi"])) < 1e-6
    print(f"{os.path.basename(run)}: {rows} ratings logged, {match} equal _heuristic_phi ({100 * match / rows:.1f}%)")
