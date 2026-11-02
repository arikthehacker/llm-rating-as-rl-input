"""F-window: every window ends at the point being labeled. Published code: (a) the first state at cursor 25 holds
x_0..x_24 and the next state jumps to x_26, so x_25 is never seen; (b) the autoencoder term reads x_{t-25}..x_{t-1},
excluding x_t; (c) the potential uses the same lagged windows (phi of the previous window, not the current one)."""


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
    assert src.count(c) >= 2, src.count(c)
    i = src.index(c)     # live train_wrapper first
    return src[:i] + ("                    s=ts['value'][tc - n_steps + 1:tc + 1].values,   # FIX F-window\n"
                      "                    s2=ts['value'][tc - n_steps + 2:tc + 2].values,\n") + src[i + len(c):]
