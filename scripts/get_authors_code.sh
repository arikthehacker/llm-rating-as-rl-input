#!/bin/bash
# Fetch the authors' code at the commit used in the report into upstream/ (not part of this repository).
set -e
cd "$(dirname "$0")/.."
git clone https://github.com/baharehgl/Reward-Shaping-LLM upstream
git -C upstream checkout bff5998008674a9fef269e0288b9b8b6387dd08a
