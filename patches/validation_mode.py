"""Validation mode, for choosing settings without touching the test series. Training (episodes, warm-up and, with
warmup_on_train_only/vae_input_matches_scoring, the warm-up labels and autoencoder data) uses series index 0-54 of the sorted list; the validator
scores series 55-60 (six series, like the test set). The test series 61-66 are used nowhere. Apply with
sort_series.py so the index order is the sorted file order."""


def patch(src):
    a = "validation_separate_ratio = 0.9\n"
    assert src.count(a) == 1, src.count(a)
    src = src.replace(a, "validation_separate_ratio = 54.5 / 67   # VALMODE: training = series 0-54\n")
    b = "        while env.datasetidx < env.datasetrng * validation_separate_ratio:\n"
    assert src.count(b) == 1, src.count(b)
    src = src.replace(b, "        while env.datasetidx < env.datasetrng * validation_separate_ratio or env.datasetidx > 60:   # VALMODE\n")
    c = "                    int(env.datasetsize * (1 - validation_separate_ratio)),\n"
    assert src.count(c) >= 1, src.count(c)
    i = src.index(c)
    return src[:i] + "                    6,   # VALMODE: series 55-60\n" + src[i + len(c):]
