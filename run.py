"""Run the authors' myasp-A1.py (Reward-Shaping-LLM at commit bff5998) with a seed, an optional saved rating
source, and optional patches. The authors' files in upstream/ are never edited: with --workdir, the run uses a
copy in work/<NAME>/ and the patches are applied to that copy.

Usage (from the repository root):
    python run.py --seed 0 --llm none --out fixed-code/no-rating/seed0 --workdir w0 --patch report_aupr.py ...
See experiments/*.sh for the command of every run in the report.

What this wrapper does:
  - points ~ at ./home for this process only (USERPROFILE/HOME), so the authors' hard-coded model path
    ~/llama-models/Llama-3.2-3B resolves to ./home/llama-models/Llama-3.2-3B.
  - sets OPENAI_API_KEY to a placeholder (llm_shaping.py refuses to start without one; no OpenAI call is made)
    and LLM_CHOICE.
  - seeds Python and NumPy (the authors' code sets no seed).
  - after the run, moves the output folder (exp/A1_LP200_AL1000_d0.96, reused every run) to runs/<--out>/
    (the same layout as results/) and writes run_info.json next to it.
"""
import argparse, json, os, platform, random, runpy, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(ROOT, "upstream")
HOME = os.path.join(ROOT, "home")
EXP = os.path.join(REPO, "exp", "A1_LP200_AL1000_d0.96")   # name built by train_wrapper(200, 1000, 0.96)

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--llm", default="llama-3", choices=["llama-3", "phi-2", "none"])
# --llm none: no model is loaded and the LLM term is exactly 0 for every step, through the paper's own
#   PHI_SCALE setting (llm_shaping.py multiplies every rating by it). The control for "does the LLM matter?".
# Variants (default = exact run, as before). Each is applied from outside the paper's files:
#   --single-load   skip the paper's importlib.reload(llm_shaping) (myasp-A1.py line 37). The reload loads
#                   the LLM a second time; on an 8 GB GPU that copy does not fit and runs on the CPU
#                   (~10 s per rating instead of ~0.3 s). The reloaded module runs the same code, so
#                   only speed changes.
#   --prompt arrow  base model, the paper's prompt + " ->" (the few-shot lines end "-> {...}", the last
#                   line had no arrow and the base model returned empty text). Implies --single-load.
#   --prompt chat   Llama-3.2-3B-Instruct with the paper's prompt sent as a user message through the
#                   model's chat template, same generation settings. Implies --single-load.
#   --prompt prefill  base model, the paper's prompt + ' -> {"severity":' so the answer starts in the
#                   format of the prompt's own examples. With the paper's prompt the base model's first
#                   token is <|end_of_text|> (scripts/check_llama_empty_answer.py); this makes the next token the rating.
#                   Greedy, 5 new tokens; the number is passed to the paper's parser as {"severity": x}.
#                   If no number comes back, the paper's z-score fallback is used as before.
#   --prompt cache  ratings come from a saved file (ratings/claude_<model>_ratings.json, made by
#                   raters/rate_claude.py with the paper's instructions and examples), looked up by the
#                   z-scored sequence text the paper's code puts in its prompt. A window missing from the file
#                   gets one live claude call with the same prompt. No local model is loaded.
#   --rater llama-prefill | zscore  (with --prompt cache) saved Llama prefill ratings (raters/rate_llama.py) or the
#                   paper's z-score fallback for every window (raters/rate_zscore.py); no model is loaded.
#   --rater oracle  (with --prompt cache) the "rating" is the true label of the window's last point, from
#                   ratings/oracle_ratings.json (raters/rate_oracle.py): the best rating any LLM could give. No live calls.
# --workdir NAME    run in work/NAME, a copy of upstream/ without .git, so several runs can go at once
#                   (upstream/'s own exp/ folder is shared). The three .py files are re-copied each run.
# --sub OLD::NEW    replace the text OLD (must occur exactly once) with NEW in the work copy of myasp-A1.py
#                   only, for setting experiments. Needs --workdir. Recorded in run_info.json.
# --out PATH        where the result goes, under runs/ (for example fixed-code/oracle-as-input/seed0).
#                   Without it: runs/<llm><variant>_<tag>_seed<N>, the name the saved run records were made with.
# --tag TAG         appended to that default folder name.
ap.add_argument("--rater", default="haiku")
ap.add_argument("--out", default=None)
ap.add_argument("--workdir", default=None)
ap.add_argument("--sub", action="append", default=[])
ap.add_argument("--tag", default="")
# --patch FILE      a Python file in patches/ defining patch(src) -> src, applied to the work copy of myasp-A1.py
#                   (optionally also patch_env(src) for env.py and patch_llm(src) for llm_shaping.py)
#                   after --sub (needs --workdir). Each patch asserts every edit lands exactly where intended.
ap.add_argument("--patch", action="append", default=[])
ap.add_argument("--single-load", action="store_true")
ap.add_argument("--prompt", default="orig", choices=["orig", "arrow", "chat", "prefill", "cache"])
a = ap.parse_args()
if a.prompt != "orig":
    a.single_load = True
variant = "" if (a.prompt == "orig" and not a.single_load) else \
    ("_" + (a.prompt if a.prompt != "orig" else "orig") + "-single")
if a.prompt == "cache":
    variant = f"_{a.rater}-cache"

if a.patch and not a.workdir:
    sys.exit("--patch needs --workdir (upstream/ is never edited)")
if a.sub and not a.workdir:
    sys.exit("--sub needs --workdir (upstream/ is never edited)")
PAPER = REPO
if a.workdir:
    REPO = os.path.join(ROOT, "work", a.workdir)
    if not os.path.exists(REPO):
        shutil.copytree(PAPER, REPO, ignore=shutil.ignore_patterns(".git", "SMD", "KPI_data", "exp", "__pycache__"))
    for fn in ("myasp-A1.py", "llm_shaping.py", "env.py"):
        shutil.copy2(os.path.join(PAPER, fn), os.path.join(REPO, fn))
    src = open(os.path.join(REPO, "myasp-A1.py"), encoding="utf-8").read()
    for s in a.sub:
        old, new = (x.replace(r"\n", "\n") for x in s.split("::", 1))   # a literal \n in --sub means a line break
        if src.count(old) != 1:
            sys.exit(f"--sub {old!r} occurs {src.count(old)} times in myasp-A1.py, need exactly 1")
        src = src.replace(old, new)
    _side = {"env.py": [], "llm_shaping.py": []}
    for pf in a.patch:
        _ns = {}; exec(open(os.path.join(ROOT, "patches", pf), encoding="utf-8").read(), _ns)
        if "patch" in _ns:
            src = _ns["patch"](src)
        if "patch_env" in _ns:            # optional: edits to the work copy of env.py
            _side["env.py"].append(_ns["patch_env"])
        if "patch_llm" in _ns:            # optional: edits to the work copy of llm_shaping.py
            _side["llm_shaping.py"].append(_ns["patch_llm"])
    open(os.path.join(REPO, "myasp-A1.py"), "w", encoding="utf-8").write(src)
    for _fn, _fns in _side.items():
        if _fns:
            _s = open(os.path.join(REPO, _fn), encoding="utf-8").read()
            for _f in _fns:
                _s = _f(_s)
            open(os.path.join(REPO, _fn), "w", encoding="utf-8").write(_s)
    if os.path.exists(os.path.join(REPO, "exp")):
        shutil.rmtree(os.path.join(REPO, "exp"))
EXP = os.path.join(REPO, "exp", "A1_LP200_AL1000_d0.96")
out = os.path.join(ROOT, "runs", *(a.out.split("/") if a.out else [f"{a.llm}{variant}{('_' + a.tag) if a.tag else ''}_seed{a.seed}"]))
if os.path.exists(out):
    sys.exit(f"{out} already exists; refusing to overwrite a result.")

REAL_ENV = dict(os.environ)          # the claude CLI needs the real home folder for its sign-in
os.environ["USERPROFILE"] = HOME
os.environ["HOME"] = HOME
os.environ.setdefault("OPENAI_API_KEY", "placeholder-not-used")
os.environ["LLM_CHOICE"] = a.llm
if a.llm == "none":
    os.environ["PHI_SCALE"] = "0"
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

random.seed(a.seed)
import numpy as np
np.random.seed(a.seed)

if a.single_load:
    import importlib
    sys.path.insert(0, REPO)
    if a.prompt in ("chat", "cache"):
        os.environ["LLM_CHOICE"] = "none"          # import the helpers without loading the base model
    import llm_shaping as L
    if a.prompt == "arrow":
        _orig_build = L._build_prompt
        L._build_prompt = lambda txt: _orig_build(txt) + " ->"
    elif a.prompt == "prefill":
        import re as _re
        _p = L._llama_pipe; _tok, _mdl = _p.tokenizer, _p.model
        PREFILL_STATS = {"calls": 0, "number": 0}
        def _prefill(prompt):
            ids = _tok(prompt + ' -> {"severity":', return_tensors="pt").to(_mdl.device)
            o = _mdl.generate(**ids, max_new_tokens=5, do_sample=False, temperature=None, top_p=None,
                              pad_token_id=_tok.eos_token_id)
            txt = _tok.decode(o[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
            m = _re.search(r"[-+]?\d*\.?\d+", txt)
            PREFILL_STATS["calls"] += 1; PREFILL_STATS["number"] += bool(m)
            return [{"generated_text": '{"severity": %s}' % m.group() if m else ""}]
        L._llama_pipe = _prefill
    elif a.prompt == "cache":
        import json as _json
        _files = {"oracle": "oracle_ratings.json", "llama-prefill": "llama_prefill_ratings.json", "zscore": "zscore_ratings.json"}
        _cache = _json.load(open(os.path.join(ROOT, "ratings", _files.get(a.rater, f"claude_{a.rater}_ratings.json"))))
        CACHE_STATS = {"rater": a.rater, "calls": 0, "hits": 0, "live": 0, "live_failed": 0}
        _hdr = L._build_prompt("X").rsplit("Sequence:", 1)[0]
        def _cached(prompt):
            CACHE_STATS["calls"] += 1
            k = prompt.rsplit("Sequence: [", 1)[1].rstrip("]")
            if k in _cache:
                CACHE_STATS["hits"] += 1
                if _cache[k] is None:                    # saved model answer had no number: paper's fallback applies
                    return [{"generated_text": ""}]
                return [{"generated_text": '{"severity": %s}' % _cache[k]}]
            CACHE_STATS["live"] += 1
            if a.rater in ("oracle", "llama-prefill", "zscore"):   # saved files cover every window; no live calls
                CACHE_STATS["live_failed"] += 1
                return [{"generated_text": ""}]
            q = (_hdr + "\nScore each of the following 1 sequences independently.\n"
                 "Return ONLY a JSON array of 1 severities, in the same order, and nothing else.\n\n1. [" + k + "]")
            try:
                r = subprocess.run(["claude", "-p", "--model", a.rater, "--tools", "", "--no-session-persistence",
                                    "--output-format", "text"], input=q, capture_output=True, text=True,
                                   encoding="utf-8", timeout=300, cwd=HOME, shell=(os.name == "nt"), env=REAL_ENV)
                raw = r.stdout; v = float(_json.loads(raw[raw.find("["):raw.find("]", raw.find("[")) + 1])[0])
                _cache[k] = v
                return [{"generated_text": '{"severity": %s}' % v}]
            except Exception:
                CACHE_STATS["live_failed"] += 1
                return [{"generated_text": ""}]          # paper's own fallback then applies
        L._llama_pipe = _cached
        L.LLM_CHOICE = "llama-3"
        os.environ["LLM_CHOICE"] = a.llm
    elif a.prompt == "chat":
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
        p = os.path.join(HOME, "llama-models", "Llama-3.2-3B-Instruct")
        _tok = AutoTokenizer.from_pretrained(p)
        _mdl = AutoModelForCausalLM.from_pretrained(p, device_map="auto", torch_dtype=torch.float16)
        _pipe = pipeline("text-generation", model=_mdl, tokenizer=_tok, max_new_tokens=32,
                         temperature=0.0, do_sample=False, return_full_text=False)
        def _chat(prompt):
            g = _pipe([{"role": "user", "content": prompt}])[0]["generated_text"]
            return [{"generated_text": g if isinstance(g, str) else g[-1]["content"]}]
        L._llama_pipe = _chat
        L.LLM_CHOICE = "llama-3"                   # compute_potential then calls _llama_pipe
        os.environ["LLM_CHOICE"] = a.llm
    _real_reload = importlib.reload
    importlib.reload = lambda m: m if getattr(m, "__name__", "") == "llm_shaping" else _real_reload(m)

commit = subprocess.run(["git", "-C", PAPER, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
if os.path.exists(EXP):
    shutil.rmtree(EXP)   # a leftover from an earlier run would mix outputs

t0 = time.time()
os.chdir(REPO)
sys.argv = ["myasp-A1.py"]
status = "ok"
try:
    runpy.run_path("myasp-A1.py", run_name="__main__")
except BaseException as e:   # record failures too
    status = f"failed: {type(e).__name__}: {e}"
    raise
finally:
    elapsed = time.time() - t0
    os.makedirs(out, exist_ok=True)
    import glob as _glob
    if a.sub or a.patch:   # keep the exact script this run executed, so the audit can verify the change
        shutil.copy2(os.path.join(REPO, "myasp-A1.py"), os.path.join(out, "myasp-A1.executed.py"))
        for _fn in ("env.py", "llm_shaping.py"):
            if open(os.path.join(REPO, _fn), "rb").read() != open(os.path.join(PAPER, _fn), "rb").read():
                shutil.copy2(os.path.join(REPO, _fn), os.path.join(out, _fn.replace(".py", ".executed.py")))
    _runs = [d for d in _glob.glob(os.path.join(REPO, "exp", "A1_*")) if os.path.isdir(d)]
    if _runs:
        _d = max(_runs, key=os.path.getmtime)
        if os.path.exists(_d + "performance.txt"):
            shutil.copy2(_d + "performance.txt", os.path.join(out, "performance.txt"))
        for _npz in _glob.glob(_d + "test_series_*.npz"):    # per-series labels, predictions, Q gaps (report_aupr)
            shutil.copy2(_npz, os.path.join(out, os.path.basename(_npz).replace(os.path.basename(_d), "")))
        shutil.move(_d, os.path.join(out, "exp"))
    import torch
    info = {
        "status": status, "seed": a.seed, "llm_choice": a.llm,
        "single_load": a.single_load, "prompt_variant": a.prompt,
        "phi_scale": os.environ.get("PHI_SCALE", "1.0"),
        "prefill_stats": globals().get("PREFILL_STATS"),
        "cache_stats": globals().get("CACHE_STATS"),
        "workdir": a.workdir, "subs": a.sub, "patches": a.patch,
        "input_rater": os.environ.get("INPUT_RATER") if a.patch else None,
        "paper_commit": commit, "entry": "myasp-A1.py -> train_wrapper(200, 1000, 0.96)",
        "elapsed_seconds": round(elapsed, 1),
        "python": platform.python_version(), "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
    }
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"[run_repro] {status}; outputs in {out}; {elapsed/60:.1f} min")
