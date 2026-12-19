#!/usr/bin/env bash
# Train overnight: continues the pipeline and pauses automatically at STOP_AT (default 08:00).
#   bash scripts/night.sh                 # fast plan (Adam for supervised stages)
#   PLAN=paper STOP_AT=07:30 bash scripts/night.sh
cd "$(dirname "$0")/.."
CK=${CK:-ckpt}
rm -f "$CK/PAUSE"                       # starting tonight means: no pause requested
mkdir -p logs
python pipeline.py --plan "${PLAN:-fast}" --ckpt "$CK" --stop_at "${STOP_AT:-08:00}" "$@" 2>&1 | tee -a logs/night_$(date +%Y%m%d).log
