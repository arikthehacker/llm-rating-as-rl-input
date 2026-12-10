"""The report's two figures, from the per-run score files (mean F1 over the six test series, the authors' metric).
authors_code.png               every run of the authors' code, by rating source, with the paper's 0.741 (report, Figure 1)
fixed_code_input_vs_bonus.png  fixed code: the rating as an input vs as the paper's bonus, seeds as dots (report, Figure 2)
Usage: python scripts/make_figures.py [--runs runs]. Reads results/ (or your runs/), writes its figures/ folder.
"""
import argparse, glob, os, re, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--runs", default=os.path.join(ROOT, "results")); a = ap.parse_args()
OUT = os.path.join(a.runs, "figures"); os.makedirs(OUT, exist_ok=True)
LINE = re.compile(r"F1-score:([0-9.eE-]+)")
BLUE, ORANGE, INK, INK2, GRID, SURF = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False})


def arm(path):
    """seed -> mean F1 over the six test series, from results/<path>/seed<N>/ (runs with all six lines only)"""
    out = {}
    for d in glob.glob(os.path.join(a.runs, *path.split("/"), "seed*")):
        m = re.fullmatch(r"seed(\d+)", os.path.basename(d)); f = os.path.join(d, "performance.txt")
        if not m or not os.path.exists(f): continue
        v = [float(x) for x in LINE.findall(open(f).read())]
        if len(v) == 6: out[int(m.group(1))] = float(np.mean(v))
    return dict(sorted(out.items()))


def f1_runs(pattern):
    return list(arm(pattern).values())


# ---- figure 1 ----
conds = [("No LLM term", "authors-code/no-llm-term"), ("Perfect ratings\n(true labels)", "authors-code/oracle-rating"),
         ("Claude Haiku\nratings", "authors-code/claude-haiku-ratings"), ("Llama 3.2 3B\n(fixed prompt)", "authors-code/llama-repaired-prompt"),
         ("z-score\n(as published)", "authors-code/as-published"),
         ("No LLM,\n10x updates", "authors-code/no-llm-term-10x-updates"), ("Perfect ratings,\n10x updates", "authors-code/oracle-rating-10x-updates")]
fig, ax = plt.subplots(figsize=(7.0, 3.1))
for i, (name, pat) in enumerate(conds):
    v = f1_runs(pat)
    xs = [i + (k - (len(v) - 1) / 2) * min(0.035, 0.6 / max(len(v), 1)) for k in range(len(v))]
    ax.scatter(xs, v, s=16, color=BLUE, alpha=0.75, linewidths=0, zorder=3)
    m = st.mean(v); ax.plot([i - 0.3, i + 0.3], [m, m], color=INK, lw=2, zorder=4)
    ax.text(i, -0.075, f"n={len(v)}", ha="center", va="top", fontsize=7.5, color=INK2)
ax.axhline(0.741, color=INK2, lw=1, ls=(0, (4, 3)), zorder=2)
ax.text(len(conds) - 0.5, 0.741, "paper, Table II (Llama): 0.741", ha="right", va="bottom", fontsize=8, color=INK2)
ax.set_xticks(range(len(conds))); ax.set_xticklabels([c[0] for c in conds], fontsize=7.5)
ax.set_ylabel("Mean F1 over the 6 test series (per run)"); ax.set_ylim(-0.12, 0.82)
ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title("Authors' code on Yahoo A1 (dots = runs, bar = mean)", fontsize=9, color=INK, loc="left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "authors_code.png"), dpi=220); plt.close(fig)


# ---- figure 2 ----
A = {("none", "-"): {k: v for k, v in arm("fixed-code/no-rating").items() if k < 5},
     ("zscore", "input"): arm("fixed-code/zscore-as-input"),
     ("oracle", "input"): arm("fixed-code/oracle-as-input"),
     ("zscore", "bonus"): arm("fixed-code/zscore-as-bonus"),
     ("oracle", "bonus"): arm("fixed-code/oracle-as-bonus")}
for k, v in A.items(): print(k, "seeds", sorted(v), "mean", round(np.mean(list(v.values())), 3) if v else None)
BLUE2, ORANGE2 = "#2B7BD8", "#E8673A"
plt.rcParams.update(plt.rcParamsDefault); plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(11, 5.6), dpi=200)
none = np.array(list(A[("none", "-")].values()))
ax.axhspan(none.mean() - none.std(ddof=1), none.mean() + none.std(ddof=1), color="#eeeeee", zorder=0)
ax.axhline(none.mean(), ls="--", color="black", lw=1.5, zorder=1)
ax.text(-0.57, none.mean() + 0.012, f"no rating {none.mean():.2f}", ha="left", fontsize=13, bbox=dict(fc="#eeeeee", ec="none", pad=1))
groups = [("zscore", "z-score\n(the code's fallback)"), ("oracle", "Perfect rater\n(true labels)")]
for gi, (k, lab) in enumerate(groups):
    for off, use, col in ((-0.17, "input", BLUE2), (0.17, "bonus", ORANGE2)):
        d = A[(k, use)]
        if not d: continue
        v = np.array(list(d.values())); x = gi + off
        ax.scatter(np.full(len(v), x) + np.linspace(-0.04, 0.04, len(v)), v, color=col, alpha=0.45, s=28, zorder=2)
        ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="o", color=col, ms=10, capsize=6, lw=2, zorder=3)
        ax.text(x + 0.07, v.mean(), f"{v.mean():.2f}", ha="left", va="center", fontsize=14, color=col, fontweight="bold",
                bbox=dict(fc="white", ec="none", pad=1, alpha=0.85))
ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[1] for g in groups]); ax.set_xlim(-0.6, 1.65); ax.set_ylim(0, 1.0)
ax.set_ylabel("F1 on the six test series")
ax.scatter([], [], color=BLUE2, label="rating as an input"); ax.scatter([], [], color=ORANGE2, label="rating as the paper's bonus")
ax.legend(loc="upper left", frameon=False, fontsize=13)
nb = min(len(v) for v in A.values())
ax.set_title(f"Fixed code on Yahoo A1: mean ± SD over seeds ({nb} per arm)", fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fixed_code_input_vs_bonus.png")); plt.close(fig)
print(f"wrote authors_code.png and fixed_code_input_vs_bonus.png in {os.path.relpath(OUT, ROOT)}")
