#!/usr/bin/env bash
# Stage 2: reward ablations of DQN-Chord (Table IX), same budget as the full DQN run.
set -e
cd "$(dirname "$0")/.."
CK=ckpt_v2
RL="--init $CK/NMD-CLSTM-64/best.pth --mutual_mc $CK/NMD-CLSTM-64/best.pth --mutual_c $CK/NMD-Mutual-64/best.pth"
COMMON="--model DQN --epochs 30 --time_budget 40 --eval_every 500 --test_batches 20 --out $CK $RL"
python train.py $COMMON --no_rgt --tag _noRGT
python train.py $COMMON --no_rh  --tag _noRH
python train.py $COMMON --no_rcp --tag _noRCP
echo ABLATION_DONE
