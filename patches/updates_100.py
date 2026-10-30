"""More training: 100 updates per episode instead of 10 (300 in total instead of 30), in the live train_wrapper only."""
def patch(src):
    old = "                    num_epoches=10,\n"
    assert src.count(old) == 1, src.count(old)
    return src.replace(old, "                    num_epoches=100,\n")
