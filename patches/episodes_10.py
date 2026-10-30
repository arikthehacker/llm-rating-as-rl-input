"""More episodes: 10 training episodes (10 series) instead of 3, in the live train_wrapper only."""
def patch(src):
    old = "\n                    num_episodes=3,\n"
    assert src.count(old) == 1, src.count(old)
    return src.replace(old, "\n                    num_episodes=10,\n")
