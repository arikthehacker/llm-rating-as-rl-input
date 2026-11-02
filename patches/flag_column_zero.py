"""F-flag: the flag column is 0 in every state, in training and at test. Published code: training states (from
states_list) have flag 0 almost everywhere, but at test the column holds the agent's own previous answers, so test
inputs differ from training inputs and a run of "anomaly" answers can lock in. The
two-output Q-network already separates the actions, so the flag carries nothing the agent needs.
Apply after window_ends_at_label.py (and after rating_as_input.py when both are used)."""


def patch(src):
    a = "            flag = 1 if i == timeseries_curser else 0\n"
    assert src.count(a) == 1, ("apply window_ends_at_label.py first", src.count(a))
    src = src.replace(a, "            flag = 0   # FIX F-flag\n")
    for b in ("    state1 = np.vstack([base, [timeseries['value'][timeseries_curser], 1]])\n",
              "    state1 = np.vstack([base, [timeseries['value'][timeseries_curser], 1, _r]])\n"):
        if src.count(b) == 1:
            return src.replace(b, b.replace("], 1", "], 0").rstrip("\n") + "   # FIX F-flag\n")
    raise AssertionError("state1 line not found")
