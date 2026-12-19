#!/usr/bin/env bash
# Shortened schedule used to validate the pipeline on a 2-core CPU (~2 h).
# Same models / hyper-parameters as run_full.sh, only fewer updates.
set -e
cd "$(dirname "$0")/.."
CK=${CK:-ckpt_cpu}
python train.py --model CLSTM  --epochs 100 --time_budget 45 --out $CK
python train.py --model Mutual --epochs 100 --time_budget 10 --out $CK
python train.py --model BLSTM  --epochs 100 --time_budget 25 --out $CK
RL="--init $CK/NMD-CLSTM-64/best.pth --mutual_mc $CK/NMD-CLSTM-64/best.pth --mutual_c $CK/NMD-Mutual-64/best.pth"
python train.py --model DQN --epochs 30 --time_budget 30 --eval_every 400 --test_batches 20 --out $CK $RL
python train.py --model PG  --epochs 30 --pg_fixed_beta 0.7 --time_budget 15 --eval_every 400 --test_batches 20 --out $CK $RL
python evaluate.py --models GT BLSTM CLSTM PG DQN --ckpt_dir $CK --out results_cpu --copy
python evaluate.py --dataset CF --models BLSTM CLSTM PG DQN --ckpt_dir $CK --out results_cpu
