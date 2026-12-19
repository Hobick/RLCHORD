"""Run the whole RL-Chord pipeline in pausable pieces (e.g. every night).

    python pipeline.py --stop_at 08:00          # start in the evening, pauses at 08:00
    python pipeline.py                          # next evening: continues where it stopped
    python pipeline.py --status                 # what is done / in progress

Pause any time with Ctrl+C or by creating a file named PAUSE in the
checkpoint folder (default ckpt/); delete it before the next run.
Each stage is train.py / evaluate.py; finished training stages are skipped
automatically, a paused one continues from its last batch, evaluation stages
are re-run only if they did not complete.
"""
import argparse
import datetime as dt
import json
import os
import signal
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rlchord.checkpoint import EXIT_PAUSED, parse_stop_at, RESUME_FILE, DONE_FILE  # noqa: E402


def stages(plan, ds, ck):
    """(name, kind, argv) for each step. 'train' stages write ckpt/<ds>-<model><tag>-64."""
    rl = ["--init", f"{ck}/{ds}-CLSTM-64/best.pth", "--mutual_mc", f"{ck}/{ds}-CLSTM-64/best.pth",
          "--mutual_c", f"{ck}/{ds}-Mutual-64/best.pth"]
    if plan == "paper":        # schedule of the paper / official code (SGD, 100 epochs)
        sup = []
        rl_epochs = ["--epochs", "30"]
        pg = []
    else:                      # "fast": Adam for the supervised part (what results_v2 used)
        sup = ["--optim", "adam", "--batch_size", "256"]
        rl_epochs = ["--epochs", "30"]
        pg = ["--pg_ramp_steps", "1000"]
    common = ["--dataset", ds, "--out", ck]
    S = [
        ("CLSTM", "train", ["--model", "CLSTM", "--epochs", "100"] + sup),
        ("Mutual", "train", ["--model", "Mutual", "--epochs", "100"] + sup),
        ("BLSTM_OH", "train", ["--model", "BLSTM_OH", "--epochs", "100"] + sup),
        ("CLSTM_OH", "train", ["--model", "CLSTM_OH", "--epochs", "100"] + sup),
        ("DQN", "train", ["--model", "DQN", "--eval_every", "500"] + rl_epochs + rl),
        ("PG", "train", ["--model", "PG", "--eval_every", "500"] + rl_epochs + pg + rl),
        ("eval_main", "eval", ["--dataset", ds, "--train_dataset", ds, "--models", "GT", "BLSTM_OH",
                               "CLSTM_OH", "CLSTM", "PG", "DQN", "--ckpt_dir", ck, "--out", f"results_{ck}",
                               "--copy"]),
        ("eval_CF", "eval", ["--dataset", "CF", "--train_dataset", ds, "--models", "BLSTM_OH", "CLSTM",
                             "PG", "DQN", "--ckpt_dir", ck, "--out", f"results_{ck}"]),
        ("DQN_noRGT", "train", ["--model", "DQN", "--eval_every", "500", "--no_rgt", "--tag", "_noRGT"] + rl_epochs + rl),
        ("DQN_noRH", "train", ["--model", "DQN", "--eval_every", "500", "--no_rh", "--tag", "_noRH"] + rl_epochs + rl),
        ("DQN_noRCP", "train", ["--model", "DQN", "--eval_every", "500", "--no_rcp", "--tag", "_noRCP"] + rl_epochs + rl),
        ("eval_ablation", "eval", ["--dataset", ds, "--train_dataset", ds, "--models", "DQN_noRGT",
                                   "DQN_noRH", "DQN_noRCP", "--ckpt_dir", ck, "--out", f"results_{ck}_ablation"]),
    ]
    return [(n, k, a + (common if k == "train" else [])) for n, k, a in S]


def train_dir(ck, ds, argv):
    model = argv[argv.index("--model") + 1]
    tag = argv[argv.index("--tag") + 1] if "--tag" in argv else ""
    return os.path.join(ck, f"{ds}-{model}{tag}-64")


def status_of(name, kind, argv, ck, ds, state):
    if kind == "eval":
        return "done" if state.get(name) == "done" else "todo"
    d = train_dir(ck, ds, argv)
    if os.path.exists(os.path.join(d, DONE_FILE)):
        return "done"
    if os.path.exists(os.path.join(d, RESUME_FILE)):
        return "paused"
    return "todo"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="fast", choices=["fast", "paper"])
    ap.add_argument("--dataset", default="NMD")
    ap.add_argument("--ckpt", default="ckpt")
    ap.add_argument("--stop_at", default=None, help="local time to pause, e.g. 08:00")
    ap.add_argument("--only", nargs="*", default=None, help="run only these stages")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="extra arguments passed to every train.py call (e.g. --extra --threads 8)")
    a = ap.parse_args()
    os.chdir(HERE)
    os.makedirs(a.ckpt, exist_ok=True)
    state_path = os.path.join(a.ckpt, "pipeline_state.json")
    state = json.load(open(state_path)) if os.path.exists(state_path) else {}
    plan = stages(a.plan, a.dataset, a.ckpt)
    if a.only:
        plan = [s for s in plan if s[0] in a.only]

    if a.status:
        for name, kind, argv in plan:
            print(f"{name:14s} {status_of(name, kind, argv, a.ckpt, a.dataset, state)}")
        return 0

    deadline = parse_stop_at(a.stop_at)
    pause_file = os.path.join(a.ckpt, "PAUSE")
    if os.path.exists(pause_file):
        print(f"{pause_file} exists - delete it to continue."); return EXIT_PAUSED
    # Ctrl+C reaches the child too; the child saves and exits with EXIT_PAUSED
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    for name, kind, argv in plan:
        st = status_of(name, kind, argv, a.ckpt, a.dataset, state)
        if st == "done":
            print(f"== {name}: done, skipping", flush=True)
            continue
        if (deadline and dt.datetime.now() >= deadline) or os.path.exists(pause_file):
            print(f"== pausing before {name}", flush=True)
            return EXIT_PAUSED
        print(f"== {name}: {'continuing' if st == 'paused' else 'starting'}  ({dt.datetime.now():%H:%M})", flush=True)
        if kind == "train":
            cmd = [sys.executable, "train.py"] + argv + a.extra
            if a.stop_at:
                cmd += ["--stop_at", a.stop_at]
        else:
            cmd = [sys.executable, "evaluate.py"] + argv
        rc = subprocess.call(cmd, preexec_fn=None if os.name == "nt" else
                             (lambda: signal.signal(signal.SIGINT, signal.SIG_DFL)))
        if rc == EXIT_PAUSED:
            print(f"== paused during {name}. Run `python pipeline.py` again to continue.", flush=True)
            return EXIT_PAUSED
        if rc != 0:
            if kind == "eval" and rc in (-signal.SIGINT, 130, 0xC000013A):
                print(f"== {name} interrupted; it will be re-run next time.", flush=True)
                return EXIT_PAUSED
            print(f"== {name} failed with exit code {rc}", flush=True)
            return rc
        if kind == "eval":
            state[name] = "done"
            json.dump(state, open(state_path, "w"), indent=1)
    print("== all stages finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
