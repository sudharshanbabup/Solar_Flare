#!/bin/bash
DATA_ROOT="$(cd "$(dirname "$0")/.." && pwd)/data"
set -e
cd "$(dirname "$0")"
export DATA=$DATA_ROOT/proc18 RAW=$DATA_ROOT/raw EXT=1
python3 experiments.py main seeds kappa alpha latency backbone series frontier bootstrap adversary windows value scale
python3 ext_experiments.py c21 c22 c23 swpc new
echo EXPDONE
