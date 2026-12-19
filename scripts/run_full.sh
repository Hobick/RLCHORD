#!/usr/bin/env bash
# Full schedule of the paper (SGD, 100 epochs) in one go; pausable with Ctrl+C,
# run again to continue. For overnight runs use scripts/night.sh.
cd "$(dirname "$0")/.."
python pipeline.py --plan paper --ckpt "${CK:-ckpt}" "$@"
