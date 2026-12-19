"""Pause / resume support.

A run can be stopped at any moment and continued later from the *same batch*:
  * Ctrl+C (or SIGTERM / Ctrl+Break) -> finish the current batch, save, exit
  * --stop_at 08:00                  -> pause automatically at that local time
  * a file named PAUSE in the checkpoint folder (or in the --out folder)
                                     -> pause at the next batch (touch PAUSE)
Everything needed to continue bit-for-bit is stored in <ckdir>/resume.pth:
weights, optimiser, DQN target net, epoch, position inside the epoch and its
shuffling order, LR-schedule counters, best score, step counter, RNG states
and the training time already spent (so --time_budget counts only real
training time across sessions).
"""
import datetime as _dt
import os
import random
import signal
import time

import numpy as np
import torch

EXIT_PAUSED = 75      # process exit code meaning "paused, can be resumed"
RESUME_FILE = "resume.pth"
DONE_FILE = "DONE"


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)          # never leaves a half-written checkpoint


def rng_state():
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(st["cuda"])
        except Exception:   # different number of GPUs: fine, just less reproducible
            pass


def parse_stop_at(s):
    """'08:00' -> the next datetime with that local clock time."""
    if not s:
        return None
    h, m = (int(x) for x in s.split(":"))
    now = _dt.datetime.now()
    t = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if t <= now:
        t += _dt.timedelta(days=1)
    return t


class Pauser:
    """Decides when to stop. Call .should_stop() between batches."""

    def __init__(self, stop_at=None, pause_files=(), save_every_min=10.0):
        self.deadline = parse_stop_at(stop_at)
        self.pause_files = [p for p in pause_files if p]
        self.save_every = save_every_min * 60
        self.requested = None
        self._last_save = time.time()
        self._hits = 0
        sigs = [signal.SIGINT, signal.SIGTERM]
        if hasattr(signal, "SIGBREAK"):          # Windows Ctrl+Break
            sigs.append(signal.SIGBREAK)
        for s in sigs:
            try:
                signal.signal(s, self._handler)
            except (ValueError, OSError):
                pass
        if self.deadline:
            print(f"[pause] will pause automatically at {self.deadline:%Y-%m-%d %H:%M}", flush=True)

    def _handler(self, signum, frame):
        self._hits += 1
        if self._hits >= 3:
            raise KeyboardInterrupt          # emergency: third Ctrl+C quits without saving
        self.requested = "signal"
        print("\n[pause] stop requested - finishing the current batch and saving "
              "(press Ctrl+C twice more to quit immediately without saving)", flush=True)

    def should_stop(self):
        if self.requested:
            return True
        if self.deadline and _dt.datetime.now() >= self.deadline:
            self.requested = f"stop_at {self.deadline:%H:%M}"
            return True
        for p in self.pause_files:
            if os.path.exists(p):
                self.requested = f"pause file {p}"
                return True
        return False

    def due_for_save(self):
        if time.time() - self._last_save >= self.save_every:
            self._last_save = time.time()
            return True
        return False


class Clock:
    """Training time that survives pauses."""

    def __init__(self, already_spent_s=0.0):
        self.base = already_spent_s
        self.t0 = time.time()

    def seconds(self):
        return self.base + time.time() - self.t0

    def minutes(self):
        return self.seconds() / 60
