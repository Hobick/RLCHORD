#!/usr/bin/env bash
# Stage 1 of the longer CPU run: models for Tables V-VII.
set -e
cd "$(dirname "$0")/.."
CK=ckpt_v2
python train.py --model Mutual --resume ckpt_cpu/NMD-Mutual-64/best.pth --reset_optim --optim adam --batch_size 256 --epochs 100 --time_budget 20 --out $CK
RL="--init $CK/NMD-CLSTM-64/best.pth --mutual_mc $CK/NMD-CLSTM-64/best.pth --mutual_c $CK/NMD-Mutual-64/best.pth"
python train.py --model DQN --epochs 30 --time_budget 60 --eval_every 500 --test_batches 20 --out $CK $RL
python train.py --model PG  --epochs 30 --pg_ramp_steps 1000 --time_budget 30 --eval_every 400 --test_batches 20 --out $CK $RL
python train.py --model BLSTM_OH --optim adam --batch_size 256 --epochs 100 --time_budget 30 --out $CK
python train.py --model CLSTM_OH --optim adam --batch_size 256 --epochs 100 --time_budget 30 --out $CK
echo STAGE1_TRAIN_DONE
