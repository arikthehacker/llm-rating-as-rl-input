# Where should a language model's rating enter an RL agent?

Code for my CS 446 (Reinforcement Learning, Portland State University, Fall 2026) final project: a reproduction of
Golchin, Rekabdar and Justo, "LLM-Enhanced Reinforcement Learning for Time Series Anomaly Detection"
(arXiv:2601.02511, 2026), and one extension. The report is submitted separately.

The paper trains a DQN with an LSTM layer to label each point of a Yahoo A1 series as normal or anomalous. A language
model rates each 25-point window, and the rating enters the reward as a potential-based shaping bonus.

1. **Reproduction.** I could not reproduce the reported F1 of 0.741 with the published code and the environments I
   tested (0.182 ± 0.128 over five runs). In my runs the Llama-3.2-3B call returns an empty answer and the code falls
   back to a z-score rule.
2. **Extension.** On a fixed version of the code (13 changes, `patches/README.md`), I gave the rating to the agent as an
   input instead of as a bonus. With the flag history disabled, the bonus cancels from the difference between the two
   action targets, while an input can change which action the agent prefers.

## Inspect the results

No data or model is needed for this part.

```
run.py         runs the authors' code with a seed, a rating source and a list of patches
patches/       each change to the authors' code, one file per change (patches/README.md says what and why)
raters/        build the rating files: perfect, shuffled, z-score, Llama, Claude
experiments/   one command per run: authors_code.sh, choose_training_budget.sh, fixed_code.sh
scripts/       make the tables and figures, check the patches, fetch the authors' code
results/       tables.md, figures/, and one folder per run:
  authors-code/<arm>/seed<N>/   the published code (Table I)
  fixed-code/<arm>/seed<N>/     the fixed code (Table II)
  validation/<arm>/seed<N>/     training budgets tried on the validation series
```

| To check | Look at |
|---|---|
| Every F1, AU-PR, seed and paired test in the report | `results/tables.md` |
| The scores behind one run | `results/<code>/<arm>/seed<N>/performance.txt`, and `run_info.json` for how it ran |
| What changed in the authors' code, and why | `patches/README.md` |
| Rebuild the tables and figures | `python scripts/make_tables.py`, `python scripts/make_figures.py` |

Headline comparison (fixed code, Yahoo A1 test series, five matched seeds, mean F1 ± SD over seeds):

| Rating | Use | F1 |
|---|---|---|
| None | - | 0.301 ± 0.183 |
| Perfect (true label of the window's last point) | bonus | 0.299 ± 0.158 |
| Perfect, shuffled across windows | input | 0.267 ± 0.156 |
| Perfect | input | 0.717 ± 0.067 |

The perfect bonus changed mean F1 by -0.002 against no rating (paired, p = 0.90). As an input it beat the bonus by
+0.418 (p = 0.0009). Every other arm, the published-code table and the tests are in `results/tables.md`.

![Authors' code](results/figures/authors_code.png)
![Fixed code](results/figures/fixed_code_input_vs_bonus.png)

## Rerun the experiments

The authors' code, Yahoo A1 and Llama-3.2-3B are not included:

- **The authors' code** has no license, so `scripts/get_authors_code.sh` clones it into `upstream/` at commit bff5998.
  `run.py` never edits it: patched runs use a copy in `work/`.
- **Yahoo A1** is licensed by Yahoo Webscope. Place it at `upstream/ydata-labeled-time-series-anomalies-v1_0/A1Benchmark/`,
  the path the authors' code uses. Nothing built from the data is included; `results/` holds only per-series scores.
- **Llama-3.2-3B** comes from Hugging Face (Meta's license); place it in `home/llama-models/Llama-3.2-3B/`.

```bash
pip install -r requirements.txt                 # Python 3.11
bash scripts/get_authors_code.sh                # the authors' code at bff5998 -> upstream/
python scripts/check_patches.py                 # every patch list must say "ok"

python raters/rate_oracle.py                    # perfect rating (true labels)   -> ratings/
python raters/rate_oracle_shuffled.py           # perfect rating, shuffled       -> ratings/
python raters/rate_zscore.py                    # the code's z-score fallback    -> ratings/
python raters/rate_llama.py                     # Llama-3.2-3B, repaired prompt  -> ratings/ (GPU)
python raters/rate_claude.py --model haiku --all-windows   # needs the claude command-line tool

bash experiments/authors_code.sh                # Table I, 76 runs                  -> runs/authors-code/
bash experiments/choose_training_budget.sh      # validation series only, 18 runs   -> runs/validation/
bash experiments/fixed_code.sh                  # Table II, 54 runs                 -> runs/fixed-code/
python scripts/make_tables.py --runs runs       # -> runs/tables.md (results/ is left as it is)
python scripts/make_figures.py --runs runs      # -> runs/figures/
```

New runs go to `runs/`, in the same layout as `results/` (which holds the saved runs the report uses). Each line of
`experiments/*.sh` has its own work folder, so lines can run in parallel if the GPU has room. Run times on one PC
(RTX 2080, 8 CPU threads): the authors' code with saved ratings about 3 minutes per run, with Llama loaded 10 to 37
minutes, the exact original setup (Llama loaded twice) 35 hours; the fixed code 34 to 57 minutes.

**Data split.** Series are named `real_1` to `real_67`. Test: real_65, 66, 67, 7, 8, 9 (the last six in the authors'
file order on Windows, and positions 61-66 once the list is sorted as text). Validation, used only to choose the
training budget: real_6, 60, 61, 62, 63, 64 (sorted positions 55-60). Training: the other 55.

## Checks done on this repository

- `scripts/check_patches.py` applies every patch list on a fresh clone at bff5998. It also works out which windows
  each action's bonus reads. With `window_ends_at_label_both_actions.py`, used by every bonus run of the fixed code, both actions read
  w_t and w_t+1. With the earlier `window_ends_at_label.py` they read different windows; it was used only in runs without a
  bonus, where the shaping term is 0 (`patches/README.md`).
- For the six test-run patch lists whose runs saved their executed script, the patched code is byte-identical to
  what ran.
- The perfect, z-score and shuffled rating files rebuild byte-identical to the files the runs used.

## Notes

- Seeds fix Python and NumPy, but TensorFlow's graph seed does not survive the authors' `reset_default_graph`, so a
  rerun with the same seed can differ. Two same-seed reruns gave 0.213 against the saved 0.149 (published code, no
  LLM term) and 0.630 against 0.679 (fixed code, perfect rating as input). The reported values are the saved runs.
- Table I runs the authors' code unpatched, and its `env.py` lists series in file-system order. On Linux or macOS
  the split can differ from the one above; the fixed code sorts the list (`sort_series.py`).
- In the fixed-code bonus runs, 11 to 17 of about 12,800 rating lookups per run found no rating and got the z-score
  fallback (`cache_stats` in `run_info.json`).
- Seed 2 of the chosen validation budget ran twice by mistake; `results/tables.md` lists both runs.
- Claude Haiku's answers vary between calls, so a rebuilt Haiku rating file will differ from the saved one.
- On Windows, set `PYTHONIOENCODING=utf-8` (the experiment scripts do). Use `python3` where `python` is not on the path.

## License

MIT (`LICENSE`), for the code and results in this repository. The authors' code, Yahoo A1 and Llama-3.2-3B
are not included and keep their own terms.

## References

- B. Golchin, B. Rekabdar, and D. Justo, "LLM-enhanced reinforcement learning for time series anomaly detection,"
  arXiv:2601.02511, 2026.
- Reward-Shaping-LLM, GitHub repository, https://github.com/baharehgl/Reward-Shaping-LLM, commit bff5998.
- Yahoo! Research, "S5: A labeled anomaly detection dataset, version 1.0," Yahoo Webscope, 2015.
