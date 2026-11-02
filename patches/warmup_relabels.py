"""F-warm: the warm-up labels new points on each revisit, and does not spread pseudo-labels from its 10 seed labels.
Published code: the Isolation Forest and each series' states never change, so every revisit picks the same 10 points
(at most 670 distinct oracle labels behind ~1,500 replay transitions), and label spreading from those 10 labels marks
about 16 points per series as anomalies, about half of them wrongly, which then earn the +5 catch reward.
Pseudo-labeling during the training episodes, which is accurate, is kept."""


def patch(src):
    a = ("        warm_samples = np.argsort(pred_score)[:5]\n"
         "        warm_samples = np.append(warm_samples, np.argsort(pred_score)[-5:])\n")
    assert src.count(a) == 1, src.count(a)
    src = src.replace(a, "        _seen = WARM_SEEN.setdefault(env.datasetidx, set())   # FIX F-warm\n"
                         "        _order = [int(i) for i in np.argsort(pred_score) if int(i) not in _seen]\n"
                         "        warm_samples = np.array(_order[:5] + _order[-5:], dtype=int)\n"
                         "        _seen.update(warm_samples.tolist())\n")
    b = "def q_learning(env, sess, qlearn_estimator, target_estimator, num_episodes, num_epoches,\n"
    assert src.count(b) == 1, src.count(b)
    src = src.replace(b, "WARM_SEEN = {}   # FIX F-warm: oracle-labeled warm-up points per series\n\n\n" + b)
    c = ("        for index in certainty_index:\n"
         "            pseudo_label = lp_model.transduction_[index]\n"
         "            env.timeseries['label'][index + n_steps] = pseudo_label\n"
         "        if len(replay_memory) >= replay_memory_init_size:\n")
    assert src.count(c) == 1, src.count(c)
    return src.replace(c, "        certainty_index = []   # FIX F-warm: no pseudo-labels from the 10 warm-up labels\n" + c)
