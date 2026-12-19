#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
CK=ckpt_v2
python train.py --model BLSTM_OH --optim adam --batch_size 256 --epochs 100 --time_budget 30 --out $CK
python train.py --model CLSTM_OH --optim adam --batch_size 256 --epochs 100 --time_budget 30 --out $CK
echo OH_DONE
