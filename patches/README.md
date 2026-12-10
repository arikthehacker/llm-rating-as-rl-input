# Changes to the authors' code

Each change is a small script in `patches/` that edits a copy of the authors' files in memory and asserts that its
edits find the text they replace (`python scripts/check_patches.py` applies them all). The authors' files are never
edited. The fixed code in the report is the 12 fixes below plus a larger training budget (1000 updates per episode
and 10 training episodes, chosen on validation series before any test run): 13 changes in the report's count.
`report_aupr.py` only adds reporting (AU-PR and saved predictions); it does not change training.

| Patch | What it changes |
|---|---|
| `sort_series.py` | F-split: sort the data file list, so the train/test split does not depend on the operating system's file order. Windows already returns this order (test = real_65, 66, 67, 7, 8, 9), so on Windows this changes nothing. The report's runs ran on Windows, so this patch did not change them. |
| `warmup_on_train_only.py` | F-leak: the warm-up (IsolationForest fit and the oracle labels it reveals) uses training series only. In the published code it cycles through all 67 series, test series included. |
| `vae_input_matches_scoring.py` | F-vae: the autoencoder is trained on the same kind of input it is scored on. Published code: it trains on standardized windows of raw values from normal-data/ (all 67 series, test included) but is scored on windows of per-series min-max values. Fixed: windows of per-series min-max values (scaled exactly as env.py does) from the training series only (same sorted order and 0.9 split as the agent), skipping windows that contain a labeled anomaly, no extra standardization. |
| `use_trained_vae.py` | F-vaeinit: the trained autoencoder is the one used in the reward. Published code: after loading vae_model.h5 it runs tf.compat.v1.global_variables_initializer() in a new session, which re-initializes the autoencoder's weights too, so the reward uses a randomly initialized network. Fix: reload the saved weights after the initializer, and print a check that the weights now equal the saved file. |
| `use_computed_lambda.py` | F-lambda: the autoencoder weight lambda(t) follows Eq. (5) as the code already computes it (init 10, alpha 0.001, target 0, bounds [0.1, 10]). Published code computes and logs it but the reward always uses 10. |
| `window_ends_at_label.py` | F-window: every window ends at the point being labeled. Published code: (a) the first state at cursor 25 holds x_0..x_24 and the next state jumps to x_26, so x_25 is never seen; (b) the autoencoder term reads x_{t-25}..x_{t-1}, excluding x_t; (c) the potential uses the same lagged windows (phi of the previous window, not the current one). Part (c) shifts the windows of action 0 only; runs with a bonus use `window_ends_at_label_both_actions.py` (below). |
| `jump_sets_window.py` | F-next: when training jumps the cursor to a labeled sample, the environment's current window is set to that sample's window, so env.step builds the next state from it. Published code builds it from whatever window was left over from the previous step. |
| `no_bootstrap_at_end.py` | F-done: no bootstrap from the state after the last point of a series. Published code stores `done` but never uses it. |
| `small_output_init.py` | F-init: the Q-network's output layer starts small (weights normal with std 0.01, bias 0). Published code draws both from a standard normal (std 1), so with few updates each run's outcome is mostly set by the random draw of the output bias: flag everything, flag nothing, or in between. |
| `flag_column_zero.py` | F-flag: the flag column is 0 in every state, in training and at test. Published code: training states (from states_list) have flag 0 almost everywhere, but at test the column holds the agent's own previous answers, so test inputs differ from training inputs and a run of "anomaly" answers can lock in. The two-output Q-network already separates the actions, so the flag carries nothing the agent needs. Apply after window_ends_at_label.py (and after rating_as_input.py when both are used). |
| `warmup_relabels.py` | F-warm: the warm-up labels new points on each revisit, and does not spread pseudo-labels from its 10 seed labels. Published code: the Isolation Forest and each series' states never change, so every revisit picks the same 10 points (at most 670 distinct oracle labels behind ~1,500 replay transitions), and label spreading from those 10 labels marks about 16 points per series as anomalies, about half of them wrongly, which then earn the +5 catch reward. Pseudo-labeling during the training episodes, which is accurate, is kept. |
| `report_aupr.py` | F-metric (reporting only, training unchanged): the validator also saves, per test series, the true labels, the predictions and the Q-value gap Q(anomaly) - Q(normal), and writes AU-PR from that gap on each line of performance.txt (after F1, so existing parsers still read P/R/F1). Pooled F1 is computed afterwards. Reporting only. |
| `updates_1000.py` + `episodes_10.py` | More training: 1000 updates per episode instead of 10, in the live train_wrapper only. More episodes: 10 training episodes (10 series) instead of 3, in the live train_wrapper only. |

## The window patch was corrected once

`window_ends_at_label_both_actions.py`: F-window, corrected (2026-12-01, found by an independent review of the code). window_ends_at_label.py shifted the windows of phi0 only: the live train_wrapper has the window pair twice (phi0 at myasp-A1.py:794 and phi1 at :800; the second train_wrapper at :919 is inside a string and never runs), and the patch replaced the first occurrence. In every fixed-code bonus run, action 0 got g*Phi(w_t+1) - Phi(w_t) and action 1 got g*Phi(w_t) - Phi(w_t-1): an action-dependent term. This patch is window_ends_at_label.py with BOTH pairs shifted, and asserts that phi0 and phi1 then read the same windows (the bonus is equal for both actions, as in the published code).

Runs without a bonus (no rating, rating as an input, discount-factor and VAE runs) used `window_ends_at_label.py`. With no
bonus the two patches give the same agent: they differ only in which windows the shaping term reads, and that term
is 0 (`--llm none` sets the authors' `PHI_SCALE` to 0, and `llm_shaping.py` multiplies every rating by it).

The two bonus rows of Table II (z-score fallback and perfect rating, used as a bonus) come only from runs with
`window_ends_at_label_both_actions.py`: `results/fixed-code/zscore-as-bonus/` and `results/fixed-code/oracle-as-bonus/`,
seeds 0 to 4. Their commands are in `experiments/fixed_code.sh`, and each `run_info.json` lists the patches the run
used, under the names the files had then (`fix_window_both.py` is `window_ends_at_label_both_actions.py`; the table
at the end of this file maps every old name).
`scripts/check_patches.py` evaluates which windows each action's bonus reads, and fails if a patch list with
`window_ends_at_label_both_actions.py` does not give both actions w_t and w_t+1.

In those bonus runs, 11 to 17 of about 12,800 rating lookups per run (about 0.1%) found no entry in the rating file
and got the authors' z-score fallback (`cache_stats` in each `run_info.json`). The likely cause is a window at the
end of a series that is one point short after the window shift.

## Choosing the training budget (validation series only)

`validation_mode.py`: Validation mode, for choosing settings without touching the test series. Training (episodes, warm-up and, with warmup_on_train_only/vae_input_matches_scoring, the warm-up labels and autoencoder data) uses series index 0-54 of the sorted list; the validator scores series 55-60 (six series, like the test set). The test series 61-66 are used nowhere. Apply with sort_series.py so the index order is the sorted file order.

`updates_300.py`: More training: 300 updates per episode instead of 10, in the live train_wrapper only. The budgets tried were 100, 300 and 1000 updates per
episode, each with 3 and 10 episodes (`experiments/choose_training_budget.sh`, 3 seeds each); 1000 x 10 was chosen.

## Extension and controls

`rating_as_input.py`: Extension: give the agent the rating as an INPUT instead of (or besides) a reward bonus.  Each row of the agent's 25-row state gets a third value, the rating of the 25-point window that ends at that row's point (0 for rows with no full window yet). The rating source is the environment variable INPUT_RATER:   zscore          the paper's own fallback formula (_heuristic_phi), computed on the spot   <path>.json     a saved rating file keyed like raters/*.py (z-scored prompt text of the rounded window) Everything else is unchanged. Two places in the paper's code assume exactly 2 channels; both are edited so they keep doing what they did before (the warm-up Isolation Forest still sees value and flag only). The script prints INPUT_RATING_STATS at the end (calls and windows missing from the file; missing windows get 0.5).

`vae_term_off.py`: Ablation (report, Table II, last row): the VAE reward term is multiplied by 0. It is added equally to both actions.

`discount_0.py`: Discount factor 0 instead of 0.96 (a method correction, not a bug fix). The next window does not depend on the action, so the task is a contextual bandit: the discounted future term is the same for both actions and cannot change the best action (report, Method), but it adds a large, moving, self-estimated term (about +20) to every target. With gamma 0 the agent learns the immediate reward only. The potential-based term becomes -phi(s) (still the same for both actions). The experiment folder name changes to ..._d0.00; run.py finds it by glob.

`updates_100.py`: More training: 100 updates per episode instead of 10 (300 in total instead of 30), in the live train_wrapper only.

## Names in the run records

Each saved `run_info.json` lists the patches under the names they had when the run was made:

| Name in run_info.json | File now |
|---|---|
| `fix_metric.py` | `report_aupr.py` |
| `fix_split.py` | `sort_series.py` |
| `fix_leak.py` | `warmup_on_train_only.py` |
| `fix_vae.py` | `vae_input_matches_scoring.py` |
| `fix_vaeinit.py` | `use_trained_vae.py` |
| `fix_lambda.py` | `use_computed_lambda.py` |
| `fix_window_both.py` | `window_ends_at_label_both_actions.py` |
| `fix_window.py` | `window_ends_at_label.py` |
| `fix_next.py` | `jump_sets_window.py` |
| `fix_done.py` | `no_bootstrap_at_end.py` |
| `fix_init.py` | `small_output_init.py` |
| `fix_flag.py` | `flag_column_zero.py` |
| `fix_warm.py` | `warmup_relabels.py` |
| `epochs1000.py` | `updates_1000.py` |
| `epochs100.py` | `updates_100.py` |
| `epochs300.py` | `updates_300.py` |
| `episodes10.py` | `episodes_10.py` |
| `gamma0.py` | `discount_0.py` |
| `input_rating.py` | `rating_as_input.py` |
| `no_vae.py` | `vae_term_off.py` |
| `valmode.py` | `validation_mode.py` |
