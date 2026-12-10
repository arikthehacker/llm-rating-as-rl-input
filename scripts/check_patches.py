"""Applies every patch list used in experiments/*.sh to the authors' files in upstream/, in memory, the same way run.py
does, and reports whether every edit lands exactly where intended (each patch asserts this). Nothing is written and
nothing is trained, so this takes a few seconds. Run it after setup, before the long runs.
Usage: python scripts/check_patches.py
"""
import glob, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UP = os.path.join(ROOT, "upstream")
orig = {f: open(os.path.join(UP, f), encoding="utf-8").read() for f in ("myasp-A1.py", "env.py", "llm_shaping.py")}

TC, N = 100, 25                                  # a test time step and the window length (n_steps)
GOOD = ((TC - N + 1, TC + 1), (TC - N + 2, TC + 2))  # Phi(w_t) reads the window ending at t, Phi(w_t+1) the one ending at t+1


def bonus_windows(src):
    """Evaluates the slices that the live shaping_fn passes to the shaping term for each action, at time step TC.
    Returns {"phi0": ((s_start, s_end), (s2_start, s2_end)), "phi1": ...}: s is the window of Phi(w_t), s2 of Phi(w_t+1)."""
    i = src.index("def shaping_fn(ts, tc, a):"); blk = src[i:src.index("return [phi0, phi1]", i)]
    sl = [(m.group(1), m.group(2), m.group(3)) for m in re.finditer(r"(s2?)=ts\['value'\]\[([^:\]]+):([^\]]+)\]", blk)]
    ev = lambda e: eval(e, {"tc": TC, "n_steps": N})
    pairs = [(ev(a), ev(b)) for _, a, b in sl]
    assert [k for k, _, _ in sl] == ["s", "s2", "s", "s2"], sl
    return {"phi0": (pairs[0], pairs[1]), "phi1": (pairs[2], pairs[3])}


def describe(win):
    return "same w_t, w_t+1 for both actions" if win["phi0"] == win["phi1"] == GOOD else (
        "same for both actions" if win["phi0"] == win["phi1"] else "differ by action (only matters with a bonus)")


lists = set()
for sh in glob.glob(os.path.join(ROOT, "experiments", "*.sh")):
    for line in open(sh, encoding="utf-8"):
        p = re.findall(r"--patch (\S+)", line)
        if p:
            lists.add(tuple(p))
bad = 0
for pl in sorted(lists):
    src, side = orig["myasp-A1.py"], {"env.py": orig["env.py"], "llm_shaping.py": orig["llm_shaping.py"]}
    try:
        for pf in pl:
            ns = {}
            exec(open(os.path.join(ROOT, "patches", pf), encoding="utf-8").read(), ns)
            if "patch" in ns:
                src = ns["patch"](src)
            if "patch_env" in ns:
                side["env.py"] = ns["patch_env"](side["env.py"])
            if "patch_llm" in ns:
                side["llm_shaping.py"] = ns["patch_llm"](side["llm_shaping.py"])
        compile(src, "myasp-A1.py", "exec")
        for f, s in side.items():
            compile(s, f, "exec")
        win = bonus_windows(src)
        if "window_ends_at_label_both_actions.py" in pl and win != {"phi0": GOOD, "phi1": GOOD}:
            raise AssertionError(f"bonus windows {win}, expected w_t and w_t+1 for both actions")
        print(f"ok    {len(pl):2d} patches: {' '.join(p[:-3] for p in pl)}   bonus windows: {describe(win)}")
    except Exception as e:
        bad += 1
        print(f"FAIL  {' '.join(p[:-3] for p in pl)}: {type(e).__name__}: {e}")
print(f"{len(lists)} patch lists, {bad} failed")
sys.exit(1 if bad else 0)
