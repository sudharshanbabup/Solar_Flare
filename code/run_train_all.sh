#!/bin/bash
# trains all backbones, 3 seeds each (about 25 min on 2 CPU cores)
cd "$(dirname "$0")"
for m in SolarEdge LSTM CNN Transformer; do
  for s in 0 1 2; do
    NT=2 python3 train.py --model $m --seed $s > ../results/train_${m}_s${s}.log 2>&1
    tail -1 ../results/train_${m}_s${s}.log
  done
done
echo ALLDONE
