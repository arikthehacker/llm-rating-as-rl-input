"""F-done: no bootstrap from the state after the last point of a series. Published code stores `done` but never
uses it."""


def patch(src):
    a = "                targets_batch = reward_batch + (discount_factor *\n"
    assert src.count(a) == 1, src.count(a)
    return src.replace(a, "                targets_batch = reward_batch + ((1.0 - done_batch.astype(np.float32))[:, None]"
                          " * discount_factor *   # FIX F-done\n")
