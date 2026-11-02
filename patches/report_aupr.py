"""F-metric (reporting only, training unchanged): the validator also saves, per test series, the true labels,
the predictions and the Q-value gap Q(anomaly) - Q(normal), and writes AU-PR from that gap on each line of
performance.txt (after F1, so existing parsers still read P/R/F1). Pooled F1 is computed afterwards."""


def patch(src):
    a = "            ts_values.append(state[len(state) - 1][0])\n"
    assert src.count(a) == 1, src.count(a)
    src = src.replace(a, a + "            _q = estimator.predict(state=[state]); gaps.append(float(_q[0][1] - _q[0][0]))\n")
    b = "        predictions = []\n        ground_truths = []\n        ts_values = []\n"
    assert src.count(b) == 1, src.count(b)
    src = src.replace(b, b + "        gaps = []\n")
    c = ("        rec_file.write(\"Episode {}: Precision:{}, Recall:{}, F1-score:{}\\n\""
         ".format(i_episode+1, precision, recall, f1))\n")
    assert src.count(c) == 1, src.count(c)
    new = ("        from sklearn.metrics import average_precision_score as _aps\n"
           "        _aupr = float(_aps(ground_truths, gaps)) if sum(ground_truths) > 0 else float('nan')\n"
           "        rec_file.write(\"Episode {}: Precision:{}, Recall:{}, F1-score:{}, AUPR:{}, series:{}\\n\".format("
           "i_episode+1, precision, recall, f1, _aupr, os.path.basename(str(env.repodirext[env.datasetidx]))))\n"
           "        np.savez(record_dir + 'test_series_%d.npz' % (i_episode + 1), y=np.array(ground_truths), "
           "pred=np.array(predictions), gap=np.array(gaps), series=str(env.repodirext[env.datasetidx]))\n")
    return src.replace(c, new)
