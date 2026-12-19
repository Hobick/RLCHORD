#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
while pgrep -f run_cpu_v2_oh.sh >/dev/null; do sleep 20; done
python evaluate.py --models GT BLSTM_OH CLSTM_OH CLSTM PG DQN --ckpt_dir ckpt_v2 --out results_v2 --copy
python evaluate.py --dataset CF --models BLSTM_OH CLSTM PG DQN --ckpt_dir ckpt_v2 --out results_v2
bash scripts/run_cpu_v2_ablation.sh
python evaluate.py --models DQN_noRGT DQN_noRH DQN_noRCP --ckpt_dir ckpt_v2 --out results_v2_ablation
echo ALL_DONE
