"""F-lambda: the autoencoder weight lambda(t) follows Eq. (5) as the code already computes it (init 10,
alpha 0.001, target 0, bounds [0.1, 10]). Published code computes and logs it but the reward always uses 10."""


def patch(src):
    a = "def RNNBinaryRewardFuc(timeseries, timeseries_curser, action=0, vae=None, dynamic_coef=1.0):\n"
    assert src.count(a) == 1, src.count(a)
    src = src.replace(a, "DYN_COEF = [10.0]   # FIX F-lambda: shared with q_learning\n\n\n" + a)
    for act in ("0", "1"):
        b = "                    raw_reward=RNNBinaryRewardFuc(ts, tc, %s, vae, dynamic_coef=10.0)[%s],\n" % (act, act)
        assert src.count(b) >= 1, (b, src.count(b))
        i = src.index(b)    # the live train_wrapper comes before the dead copy inside a string
        src = src[:i] + b.replace("dynamic_coef=10.0", "dynamic_coef=DYN_COEF[0]") + src[i + len(b):]
    c = "        episode_rewards.append(episode_reward)\n        coef_history.append(dynamic_coef)\n"
    assert src.count(c) == 1, src.count(c)
    return src.replace(c, c + "        DYN_COEF[0] = dynamic_coef   # FIX F-lambda\n")
