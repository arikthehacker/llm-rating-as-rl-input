"""F-window, corrected (2026-12-01, found by an independent review of the code).
window_ends_at_label.py shifted the windows of phi0 only: the live train_wrapper has the window pair twice (phi0 at
myasp-A1.py:794 and phi1 at :800; the second train_wrapper at :919 is inside a string and never runs), and the patch
replaced the first occurrence. In every fixed-code bonus run, action 0 got g*Phi(w_t+1) - Phi(w_t) and action 1 got
g*Phi(w_t) - Phi(w_t-1): an action-dependent term. This patch is window_ends_at_label.py with BOTH pairs shifted, and asserts
that phi0 and phi1 then read the same windows (the bonus is equal for both actions, as in the published code)."""


def patch(src):
    a = "        for i in range(timeseries_curser):\n            flag = 1 if i == timeseries_curser - 1 else 0\n"
    assert src.count(a) == 1, src.count(a)
    src = src.replace(a, "        for i in range(timeseries_curser - n_steps + 1, timeseries_curser + 1):   # FIX F-window\n"
                         "            flag = 1 if i == timeseries_curser else 0\n")
    b = "        current_state = np.array([timeseries['value'][timeseries_curser - n_steps:timeseries_curser]])\n"
    assert src.count(b) == 1, src.count(b)
    src = src.replace(b, "        current_state = np.array([timeseries['value']"
                         "[timeseries_curser - n_steps + 1:timeseries_curser + 1]])   # FIX F-window\n")
    c = ("                    s=ts['value'][tc - n_steps:tc].values,\n"
         "                    s2=ts['value'][tc - n_steps + 1:tc + 1].values,\n")
    new = ("                    s=ts['value'][tc - n_steps + 1:tc + 1].values,   # FIX F-window (both actions)\n"
           "                    s2=ts['value'][tc - n_steps + 2:tc + 2].values,\n")
    assert src.count(c) == 4, src.count(c)        # 2 in the live train_wrapper, 2 in the dead copy inside a string
    dead = src.index("'''\ndef train_wrapper(")
    live = src[:dead]
    assert live.count(c) == 2, live.count(c)
    src = live.replace(c, new) + src[dead:]
    i = src.index("def shaping_fn(ts, tc, a):"); j = src.index("return [phi0, phi1]", i)
    blk = src[i:j]
    assert blk.count(new) == 2 and blk.count(c) == 0, "phi0 and phi1 must read the same windows"
    return src
