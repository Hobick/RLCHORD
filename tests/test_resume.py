"""Pausing and resuming must give exactly the same weights as an uninterrupted run.

Runs a tiny configuration twice: once straight through, once interrupted
several times with Ctrl+C (SIGINT) at random moments, and compares the final
weights. Usage: python tests/test_resume.py [CLSTM|DQN|PG ...]
"""
import os
import shutil
import signal
import subprocess
import sys
import time

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PY = sys.executable
MAXB = {"CLSTM": "150", "DQN": "25", "PG": "25"}


def run(model, out, interrupts=()):
    base = [PY, "train.py", "--model", model, "--hidden", "64", "--epochs", "2", "--max_batches", MAXB[model],
            "--test_batches", "2", "--eval_every", "5", "--out", out, "--threads", "1", "--save_every", "0.05"]
    if model in ("DQN", "PG"):
        ck = os.path.join(out, "NMD-CLSTM-64", "best.pth")
        base += ["--init", ck, "--mutual_mc", ck]
    pauses = 0
    for delay in list(interrupts) + [None] * 3:
        p = subprocess.Popen(base, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if delay is not None:
            time.sleep(delay)
            p.send_signal(signal.SIGINT)
        out_txt, _ = p.communicate()
        if p.returncode == 75:
            pauses += 1
            continue
        if p.returncode == 0 or "[done]" in out_txt:     # Ctrl+C arrived after the run ended
            break
        if p.returncode == -signal.SIGINT and "[resume]" not in out_txt and "ep " not in out_txt:
            continue                                     # Ctrl+C during start-up: nothing to save
        print(out_txt); raise SystemExit(f"{model}: exit {p.returncode}")
    return pauses


def final_weights(out, model):
    st = torch.load(os.path.join(ROOT, out, f"NMD-{model}-64", "resume.pth"), map_location="cpu",
                    weights_only=False)
    assert st["finished"]
    return st["model"], st


def main(models):
    tmp = os.path.join(ROOT, ".test_resume")
    shutil.rmtree(tmp, ignore_errors=True)
    for m in models:
        a, b = os.path.join(tmp, "straight"), os.path.join(tmp, "paused")
        if m in ("DQN", "PG"):            # RL stages need a (tiny) CLSTM first
            for d in (a, b):
                if not os.path.exists(os.path.join(ROOT, d, "NMD-CLSTM-64", "best.pth")):
                    run("CLSTM", d)
        run(m, a)
        n = run(m, b, interrupts=(12, 13, 12))
        wa, sa = final_weights(a, m)
        wb, sb = final_weights(b, m)
        diff = max((wa[k].float() - wb[k].float()).abs().max().item() for k in wa)
        print(f"{m:6s} paused {n}x  steps/epochs {sa.get('step', sa['epoch'])}/{sb.get('step', sb['epoch'])}"
              f"  max |weight diff| = {diff:.2e}  {'OK' if diff < 1e-5 else 'MISMATCH'}", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["CLSTM", "DQN", "PG"])
