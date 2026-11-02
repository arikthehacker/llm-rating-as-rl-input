"""Discount factor 0 instead of 0.96 (a method correction, not a bug fix). The next window does not depend on the
action, so the task is a contextual bandit: the discounted future term is the same for both actions and cannot change
the best action (report, Method), but it adds a large, moving, self-estimated term (about +20) to every target.
With gamma 0 the agent learns the immediate reward only. The potential-based term becomes -phi(s) (still the same for
both actions). The experiment folder name changes to ..._d0.00; run.py finds it by glob."""


def patch(src):
    a = "\ntrain_wrapper(200, 1000, 0.96)"
    assert src.count(a) == 1, src.count(a)
    return src.replace(a, "\ntrain_wrapper(200, 1000, 0.0)   # discount_0 patch")
