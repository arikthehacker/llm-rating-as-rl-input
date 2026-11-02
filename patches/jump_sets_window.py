"""F-next: when training jumps the cursor to a labeled sample, the environment's current window is set to that
sample's window, so env.step builds the next state from it. Published code builds it from whatever window was
left over from the previous step."""


def patch(src):
    a = "                state = env.states_list[sample]\n                env.timeseries_curser = sample + n_steps\n"
    assert src.count(a) == 1, src.count(a)
    src = src.replace(a, a + "                env.timeseries_states = state   # FIX F-next\n")
    b = "                state = env.states_list[sample]\n                action_probs = policy(state, epsilon)\n"
    assert src.count(b) == 1, src.count(b)
    return src.replace(b, "                state = env.states_list[sample]\n"
                          "                env.timeseries_states = state   # FIX F-next\n"
                          "                action_probs = policy(state, epsilon)\n")
