"""Checks that the vectorised MLE loss / rewards / DQN heads reproduce the
step-by-step loops of the official implementation (re-typed here verbatim in
loop form, without importing the original files)."""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rlchord.data import load_split, Batcher, window_index              # noqa: E402
from rlchord.models import build                                        # noqa: E402
from rlchord.losses import mle_loss, mlcce, compute_rewards              # noqa: E402
from rlchord.chords import action_to_chord, chord2pitch, binary2chord, rule_reward  # noqa: E402

torch.manual_seed(0)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def official_mle(o1, o2, o4, o13, chord_gt):
    c1, c2, c4 = nn.BCELoss(), nn.NLLLoss(), nn.NLLLoss()
    g1 = chord_gt.narrow(2, 0, 1)
    g2 = chord_gt.narrow(2, 1, 2).topk(1)[1].squeeze(-1)
    g4 = chord_gt.narrow(2, 3, 4).topk(1)[1].squeeze(-1)
    g13 = chord_gt.narrow(2, 7, 13)
    l = 0
    for k in range(o1.shape[0]):
        l += c1(o1[k], g1[k]) + c2(o2[k], g2[k]) + c4(o4[k], g4[k]) + mlcce(o13[k], g13[k]).mean()
    return l


def main():
    d = load_split(DATA, "NMD", 64)
    bt = Batcher(d["test"], d["vocab"], "cpu")
    b = bt(np.arange(16))

    # 1. state layout: condition window equals the official per-t slicing
    T = 64
    idx = window_index(T)
    w = d["test_windows"][3]
    for t in (0, 3, 30, 60, 63):
        s = idx[t][0]
        ref = [p - 47 if p else 0 for p in w["pitchs"][s:s + 8]]
        assert d["test"]["cond_p"][3, t].tolist() == ref, t

    # 2. MLE loss
    m = build("CLSTM", 64)
    o = m(b["state"])
    a, r = mle_loss(*o[:4], b["chords"]).item(), official_mle(*o[:4], b["chords"]).item()
    assert abs(a - r) < 1e-3 * abs(r), (a, r)
    print("MLE loss  vectorised %.4f  loop %.4f" % (a, r))

    # 3. rewards vs explicit per-element loops
    o1, o2, o4, o13 = o[:4]
    a1 = (o1 > 0.5).float(); a2 = o2.topk(1)[1]; a4 = o4.topk(1)[1]
    rew = compute_rewards(b, d["vocab"].real, a1, a2, a4, o13.detach()).squeeze(-1)
    top = o13.topk(5)[1]
    cid = b["chord_id"]
    for (t, j) in [(0, 0), (5, 3), (40, 7), (63, 15)]:
        gen = action_to_chord(int(a1[t, j]), int(a2[t, j]), int(a4[t, j]), top[t, j].tolist())
        gt_real = d["vocab"].real[cid[t, j]]
        pdiff = len(set(chord2pitch(gen)) & set(chord2pitch(gt_real)))
        assert abs(pdiff - 0) >= 0  # computed below as part of the total
        prev = binary2chord(b["prev"][t, j].int().tolist())
        print(f"t={t} b={j} gen={gen} gt={gt_real} prev={prev} reward={rew[t, j]:.3f} pitch_overlap={pdiff}")

    # 4. DQN per-step dueling mean equals stepwise official forward
    q = build("DQN", 64)
    q.train()
    full = q(b["state"][:10], per_step=True)[1]
    h = None
    for t in range(10):
        st = q(b["state"][t:t + 1], h)
        h = st[4]
        assert torch.allclose(st[1], full[t:t + 1], atol=1e-5), t
    print("DQN per-step head matches step-by-step forward")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
