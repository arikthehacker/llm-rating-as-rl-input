"""Oracle ratings and a check of what the paper's preprocessing does to the windows.

Training windows are what compute_potential receives: env.py min-max scales each series to [0, 1] (float32), and
compute_potential rounds each value to 2 decimals, then z-scores the window for the prompt. This script rebuilds
every 25-point window of every A1 series that way and
  1. writes ratings/oracle_ratings.json: key = the z-scored prompt text (same key as claude_ratings.py),
     value = mean label of the last point over all windows sharing that key (1.0 = always an anomaly);
  2. reports how much the rounding collapses: distinct values per window, share of flat windows (phi = 0),
     how many distinct windows share one prompt text, and how many prompt texts mix anomaly and normal endings.
"""
import glob, json, os, collections
import numpy as np, pandas as pd, sklearn.preprocessing
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); REPO = os.path.join(ROOT, "upstream")
files = sorted(glob.glob(os.path.join(REPO, "ydata-labeled-time-series-anomalies-v1_0", "A1Benchmark", "real_*.csv")))

def znorm_text(w):
    xs = np.asarray(w, dtype=float); mu, sd = xs.mean(), xs.std()
    z = [0.0] * len(xs) if sd < 1e-8 else ((xs - mu) / sd).tolist()
    return ", ".join(f"{v:.2f}" for v in z)

labels = collections.defaultdict(list); distinct_vals = []; flat = 0; n = 0; anom_flat = 0; anom_n = 0
for f in files:
    ts = pd.read_csv(f, usecols=[1, 2], header=0, names=["value", "anomaly"]).astype(np.float32)
    ts["value"] = sklearn.preprocessing.MinMaxScaler().fit_transform(ts[["value"]])
    v = ts["value"].values; y = ts["anomaly"].values
    for t in range(25, len(v) + 1):
        w = tuple(round(float(x), 2) for x in v[t - 25:t])
        k = znorm_text(w); labels[k].append(int(y[t - 1]))
        d = len(set(w)); distinct_vals.append(d); n += 1
        if d == 1: flat += 1
        if y[t - 1] == 1:
            anom_n += 1; anom_flat += (d == 1)
oracle = {k: float(np.mean(v)) for k, v in labels.items()}
mixed = sum(1 for v in labels.values() if 0 < np.mean(v) < 1)
dv = np.array(distinct_vals)
rep = {"windows": n, "distinct_prompt_texts": len(labels),
       "flat_windows_share": round(flat / n, 4), "flat_windows_ending_on_anomaly": anom_flat, "anomaly_windows": anom_n,
       "distinct_values_per_window_percentiles_5_25_50_75_95": np.percentile(dv, [5, 25, 50, 75, 95]).tolist(),
       "windows_with_at_most_3_distinct_values": round(float((dv <= 3).mean()), 4),
       "prompt_texts_mixing_anomaly_and_normal": mixed,
       "largest_group_sharing_one_prompt_text": max(len(v) for v in labels.values())}
print(json.dumps(rep, indent=1))
json.dump(oracle, open(os.path.join(ROOT, "ratings", "oracle_ratings.json"), "w"))
json.dump(rep, open(os.path.join(ROOT, "ratings", "preprocessing_check.json"), "w"), indent=1)
