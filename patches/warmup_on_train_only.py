"""F-leak: the warm-up (IsolationForest fit and the oracle labels it reveals) uses training series only.
In the published code it cycles through all 67 series, test series included."""


def patch(src):
    a = ("    for num in range(env.datasetsize):\n        env.reset()\n"
         "        env.states_list = [s for s in env.states_list if s is not None]\n"
         "        data_train.extend(env.states_list)\n")
    assert src.count(a) == 1, src.count(a)
    src = src.replace(a, "    for num in range(env.datasetsize):\n        env.reset()\n"
                         "        env.states_list = [s for s in env.states_list if s is not None]\n"
                         "        if env.datasetidx > env.datasetrng * validation_separate_ratio:\n"
                         "            continue   # FIX F-leak\n"
                         "        data_train.extend(env.states_list)\n")
    b = ("    for t in itertools.count():\n        env.reset()\n"
         "        env.states_list = [s for s in env.states_list if s is not None]\n"
         "        data = np.array(env.states_list)")
    assert src.count(b) == 1, src.count(b)
    return src.replace(b, "    for t in itertools.count():\n        env.reset()\n"
                          "        env.states_list = [s for s in env.states_list if s is not None]\n"
                          "        while env.datasetidx > env.datasetrng * validation_separate_ratio:   # FIX F-leak\n"
                          "            env.reset()\n"
                          "            env.states_list = [s for s in env.states_list if s is not None]\n"
                          "        data = np.array(env.states_list)")
