#!/usr/bin/env bash
# Ask a running training to pause after the current batch (from any terminal).
cd "$(dirname "$0")/.."
touch "${CK:-ckpt}/PAUSE" && echo "pause requested: training will save and stop within a batch"
