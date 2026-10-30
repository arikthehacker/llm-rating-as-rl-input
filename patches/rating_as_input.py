"""Extension: give the agent the rating as an INPUT instead of (or besides) a reward bonus.

Each row of the agent's 25-row state gets a third value, the rating of the 25-point window that ends at that row's
point (0 for rows with no full window yet). The rating source is the environment variable INPUT_RATER:
  zscore          the paper's own fallback formula (_heuristic_phi), computed on the spot
  <path>.json     a saved rating file keyed like raters/*.py (z-scored prompt text of the rounded window)
Everything else is unchanged. Two places in the paper's code assume exactly 2 channels; both are edited so they keep
doing what they did before (the warm-up Isolation Forest still sees value and flag only).
The script prints INPUT_RATING_STATS at the end (calls and windows missing from the file; missing windows get 0.5).
"""
def patch(src):
    def rep(s, old, new, count=1):
        n = s.count(old)
        assert n == count, f"expected {count} of {old!r}, found {n}"
        return s.replace(old, new)
    src = rep(src, "n_input_dim = 2  # dimension of input to LSTM", '''n_input_dim = 3  # value, flag, rating of the window ending at this point (rating_as_input patch)
import json as _ijson
_IR_SRC = os.environ.get("INPUT_RATER", "zscore")
_IR_CACHE = None if _IR_SRC == "zscore" else _ijson.load(open(_IR_SRC))
INPUT_RATING_STATS = {"source": _IR_SRC, "calls": 0, "missing": 0}
def _input_rating(ts, c):
    if c < n_steps - 1:
        return 0.0
    INPUT_RATING_STATS["calls"] += 1
    w = tuple(round(float(x), 2) for x in ts['value'][c - n_steps + 1:c + 1])
    if _IR_CACHE is None:
        return float(llm_shaping._heuristic_phi(w))
    xs = np.asarray(w, dtype=float); mu, sd = xs.mean(), xs.std()
    z = [0.0] * len(xs) if sd < 1e-8 else ((xs - mu) / sd).tolist()
    k = ", ".join(f"{v:.2f}" for v in z)
    if k in _IR_CACHE:
        if _IR_CACHE[k] is None:      # saved model answer had no number: use the paper's z-score fallback
            return float(llm_shaping._heuristic_phi(w))
        return float(_IR_CACHE[k])
    INPUT_RATING_STATS["missing"] += 1
    return 0.5''')
    # first full window (cursor == n_steps): rows get their own rating (only the last row has a full window)
    src = rep(src, "            window.append([timeseries['value'][i], flag])",
                   "            window.append([timeseries['value'][i], flag, _input_rating(timeseries, i)])")
    # sliding windows: the new row gets the rating of the window ending at the new point
    src = rep(src, "    state0 = np.vstack([base, [timeseries['value'][timeseries_curser], 0]])",
                   "    _r = _input_rating(timeseries, timeseries_curser)\n"
                   "    state0 = np.vstack([base, [timeseries['value'][timeseries_curser], 0, _r]])")
    src = rep(src, "    state1 = np.vstack([base, [timeseries['value'][timeseries_curser], 1]])",
                   "    state1 = np.vstack([base, [timeseries['value'][timeseries_curser], 1, _r]])")
    # code that assumed 2 channels: keep its old behaviour
    src = rep(src, ".transpose(2, 0, 1).reshape(2, -1)[0]", ".transpose(2, 0, 1).reshape(3, -1)[0]", count=src.count(".transpose(2, 0, 1).reshape(2, -1)[0]"))
    src = rep(src, "        data = X_train_arr[:, -1].reshape(-1, 1)", "        data = X_train_arr[:, -1, :2].reshape(-1, 1)")
    src += "\nprint('INPUT_RATING_STATS', INPUT_RATING_STATS)\n"
    return src
