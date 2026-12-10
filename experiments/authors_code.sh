#!/bin/bash
# The authors' code, unchanged except the training-budget variants (report: Table I, Figure 1).
# One line per run, rebuilt from the saved run_info.json in results/authors-code/: same seed, rating source and patches.
# Run from the repository root after setup (see README). Each line writes runs/<--out> and refuses to overwrite it.
# The lines are independent (each patched run has its own work/ copy), so they can run in parallel if the GPU has room.
# INPUT_RATER must be an absolute path (run.py changes into the work copy before the run starts).
set -e
export PYTHONIOENCODING=utf-8   # the authors' code prints non-ASCII text (Windows consoles default to cp1252)

# as-published (5 runs)
python run.py --seed 0 --llm llama-3 --single-load --out authors-code/as-published/seed0
python run.py --seed 1 --llm llama-3 --single-load --out authors-code/as-published/seed1
python run.py --seed 2 --llm llama-3 --single-load --out authors-code/as-published/seed2
python run.py --seed 3 --llm llama-3 --single-load --out authors-code/as-published/seed3
python run.py --seed 4 --llm llama-3 --single-load --out authors-code/as-published/seed4

# llama-repaired-prompt (5 runs)
python run.py --seed 0 --llm llama-3 --prompt prefill --out authors-code/llama-repaired-prompt/seed0
python run.py --seed 1 --llm llama-3 --prompt prefill --out authors-code/llama-repaired-prompt/seed1
python run.py --seed 2 --llm llama-3 --prompt prefill --out authors-code/llama-repaired-prompt/seed2
python run.py --seed 3 --llm llama-3 --prompt prefill --out authors-code/llama-repaired-prompt/seed3
python run.py --seed 4 --llm llama-3 --prompt prefill --out authors-code/llama-repaired-prompt/seed4

# claude-haiku-ratings (5 runs)
python run.py --seed 0 --llm llama-3 --prompt cache --rater haiku --out authors-code/claude-haiku-ratings/seed0
python run.py --seed 1 --llm llama-3 --prompt cache --rater haiku --out authors-code/claude-haiku-ratings/seed1
python run.py --seed 2 --llm llama-3 --prompt cache --rater haiku --out authors-code/claude-haiku-ratings/seed2
python run.py --seed 3 --llm llama-3 --prompt cache --rater haiku --out authors-code/claude-haiku-ratings/seed3
python run.py --seed 4 --llm llama-3 --prompt cache --rater haiku --out authors-code/claude-haiku-ratings/seed4

# oracle-rating (20 runs)
python run.py --seed 0 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed0
python run.py --seed 1 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed1
python run.py --seed 2 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed2
python run.py --seed 3 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed3
python run.py --seed 4 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed4
python run.py --seed 5 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed5
python run.py --seed 6 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed6
python run.py --seed 7 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed7
python run.py --seed 8 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed8
python run.py --seed 9 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed9
python run.py --seed 10 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed10
python run.py --seed 11 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed11
python run.py --seed 12 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed12
python run.py --seed 13 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed13
python run.py --seed 14 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed14
python run.py --seed 15 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed15
python run.py --seed 16 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed16
python run.py --seed 17 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed17
python run.py --seed 18 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed18
python run.py --seed 19 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating/seed19

# no-llm-term (20 runs)
python run.py --seed 0 --llm none --single-load --out authors-code/no-llm-term/seed0
python run.py --seed 1 --llm none --single-load --out authors-code/no-llm-term/seed1
python run.py --seed 2 --llm none --single-load --out authors-code/no-llm-term/seed2
python run.py --seed 3 --llm none --single-load --out authors-code/no-llm-term/seed3
python run.py --seed 4 --llm none --single-load --out authors-code/no-llm-term/seed4
python run.py --seed 5 --llm none --single-load --out authors-code/no-llm-term/seed5
python run.py --seed 6 --llm none --single-load --out authors-code/no-llm-term/seed6
python run.py --seed 7 --llm none --single-load --out authors-code/no-llm-term/seed7
python run.py --seed 8 --llm none --single-load --out authors-code/no-llm-term/seed8
python run.py --seed 9 --llm none --single-load --out authors-code/no-llm-term/seed9
python run.py --seed 10 --llm none --single-load --out authors-code/no-llm-term/seed10
python run.py --seed 11 --llm none --single-load --out authors-code/no-llm-term/seed11
python run.py --seed 12 --llm none --single-load --out authors-code/no-llm-term/seed12
python run.py --seed 13 --llm none --single-load --out authors-code/no-llm-term/seed13
python run.py --seed 14 --llm none --single-load --out authors-code/no-llm-term/seed14
python run.py --seed 15 --llm none --single-load --out authors-code/no-llm-term/seed15
python run.py --seed 16 --llm none --single-load --out authors-code/no-llm-term/seed16
python run.py --seed 17 --llm none --single-load --out authors-code/no-llm-term/seed17
python run.py --seed 18 --llm none --single-load --out authors-code/no-llm-term/seed18
python run.py --seed 19 --llm none --single-load --out authors-code/no-llm-term/seed19

# no-llm-term-10x-updates (10 runs)
python run.py --seed 0 --llm none --single-load --out authors-code/no-llm-term-10x-updates/seed0 --workdir no-llm-term-10x-updates-seed0 --patch updates_100.py
python run.py --seed 1 --llm none --single-load --out authors-code/no-llm-term-10x-updates/seed1 --workdir no-llm-term-10x-updates-seed1 --patch updates_100.py
python run.py --seed 2 --llm none --single-load --out authors-code/no-llm-term-10x-updates/seed2 --workdir no-llm-term-10x-updates-seed2 --patch updates_100.py
python run.py --seed 3 --llm none --single-load --out authors-code/no-llm-term-10x-updates/seed3 --workdir no-llm-term-10x-updates-seed3 --patch updates_100.py
python run.py --seed 4 --llm none --single-load --out authors-code/no-llm-term-10x-updates/seed4 --workdir no-llm-term-10x-updates-seed4 --patch updates_100.py
python run.py --seed 5 --llm none --single-load --out authors-code/no-llm-term-10x-updates/seed5 --workdir no-llm-term-10x-updates-seed5 --patch updates_100.py
python run.py --seed 6 --llm none --single-load --out authors-code/no-llm-term-10x-updates/seed6 --workdir no-llm-term-10x-updates-seed6 --patch updates_100.py
python run.py --seed 7 --llm none --single-load --out authors-code/no-llm-term-10x-updates/seed7 --workdir no-llm-term-10x-updates-seed7 --patch updates_100.py
python run.py --seed 8 --llm none --single-load --out authors-code/no-llm-term-10x-updates/seed8 --workdir no-llm-term-10x-updates-seed8 --patch updates_100.py
python run.py --seed 9 --llm none --single-load --out authors-code/no-llm-term-10x-updates/seed9 --workdir no-llm-term-10x-updates-seed9 --patch updates_100.py

# oracle-rating-10x-updates (5 runs)
python run.py --seed 0 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating-10x-updates/seed0 --workdir oracle-rating-10x-updates-seed0 --patch updates_100.py
python run.py --seed 1 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating-10x-updates/seed1 --workdir oracle-rating-10x-updates-seed1 --patch updates_100.py
python run.py --seed 2 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating-10x-updates/seed2 --workdir oracle-rating-10x-updates-seed2 --patch updates_100.py
python run.py --seed 3 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating-10x-updates/seed3 --workdir oracle-rating-10x-updates-seed3 --patch updates_100.py
python run.py --seed 4 --llm llama-3 --prompt cache --rater oracle --out authors-code/oracle-rating-10x-updates/seed4 --workdir oracle-rating-10x-updates-seed4 --patch updates_100.py

# no-llm-term-10-episodes (5 runs)
python run.py --seed 0 --llm none --single-load --out authors-code/no-llm-term-10-episodes/seed0 --workdir no-llm-term-10-episodes-seed0 --patch episodes_10.py
python run.py --seed 1 --llm none --single-load --out authors-code/no-llm-term-10-episodes/seed1 --workdir no-llm-term-10-episodes-seed1 --patch episodes_10.py
python run.py --seed 2 --llm none --single-load --out authors-code/no-llm-term-10-episodes/seed2 --workdir no-llm-term-10-episodes-seed2 --patch episodes_10.py
python run.py --seed 3 --llm none --single-load --out authors-code/no-llm-term-10-episodes/seed3 --workdir no-llm-term-10-episodes-seed3 --patch episodes_10.py
python run.py --seed 4 --llm none --single-load --out authors-code/no-llm-term-10-episodes/seed4 --workdir no-llm-term-10-episodes-seed4 --patch episodes_10.py

# exact-original-setup (1 run)
python run.py --seed 0 --llm llama-3 --out authors-code/exact-original-setup/seed0
