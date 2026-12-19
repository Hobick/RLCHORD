"""MLE loss for the multi-hot chord representation and the RL rewards.

Vectorised re-implementation of train_utils.Reward / the MLE loss in the
official repo; numerically identical (verified against the reference loops in
tests/test_equivalence.py).
"""
import numpy as np
import torch
import torch.nn.functional as F

from .chords import action_to_chord, rule_reward, identical_pitch, binary2chord


def mlcce(s_pred, y):
    """multilabel categorical cross-entropy (Eq. 7 of the paper)."""
    s_pred = (1 - 2 * y) * s_pred
    s_neg = s_pred - y * 1e8
    s_pos = s_pred - (1 - y) * 1e8
    z = torch.zeros_like(s_pred[..., :1])
    return torch.logsumexp(torch.cat([s_neg, z], -1), -1) + torch.logsumexp(torch.cat([s_pos, z], -1), -1)


def split_gt(chords):
    """(T,B,20) multi-hot -> targets for the 4 heads."""
    return (chords[..., 0:1], chords[..., 1:3].argmax(-1), chords[..., 3:7].argmax(-1), chords[..., 7:20])


def mle_loss(o1, o2, o4, o13, chords):
    """sum over time of batch-mean losses (official: loop over k with
    BCELoss/NLLLoss(mean) + mlcce.mean())."""
    g1, g2, g4, g13 = split_gt(chords)
    l1 = F.binary_cross_entropy(o1, g1, reduction="none").mean(dim=(1, 2)).sum()
    l2 = F.nll_loss(o2.flatten(0, 1), g2.flatten(), reduction="none").view(g2.shape).mean(1).sum()
    l4 = F.nll_loss(o4.flatten(0, 1), g4.flatten(), reduction="none").view(g4.shape).mean(1).sum()
    l13 = mlcce(o13, g13).mean(1).sum()
    return l1 + l2 + l4 + l13


# --------------------------------------------------------------------- rewards
def harmony_window_params(T, cond_win=8, rule_win=3):
    """start offset (inside the 8-note condition window) of the 3-note harmony
    window and the index of the current note, per step (official logic)."""
    starts, bars = [], []
    for i in range(T):
        if i - cond_win // 2 >= 0 and i + cond_win // 2 <= T:
            start, bp = 4 - rule_win // 2, 4
        elif i < cond_win // 2:
            if i == 0:
                start, bp = 0, 0
            else:
                start, bp = i - rule_win // 2, i
        else:
            tmp = i - T + cond_win
            bp = tmp
            if tmp + 1 < cond_win - 1:
                start = tmp - rule_win // 2
            else:
                start = cond_win - 1 - rule_win + 1
        starts.append(start)
        bars.append(bp)
    return starts, bars


def decode_actions(a1, a2, a4, top13):
    """tensors (T,B,1),(T,B,1),(T,B,1),(T,B,>=5) -> nested list [T][B] of chords"""
    a1 = a1.int().squeeze(-1).tolist()
    a2 = a2.int().squeeze(-1).tolist()
    a4 = a4.int().squeeze(-1).tolist()
    t13 = top13.int().tolist()
    return [[tuple(action_to_chord(a1[t][b], a2[t][b], a4[t][b], t13[t][b]))
             for b in range(len(a1[0]))] for t in range(len(a1))]


def compute_rewards(batch, vocab_real, a1, a2, a4, act13, w_l=1.0, w_r1=1.0, w_r2=1.0, w_pitch=1.0,
                    loss13_scale=1000.0):
    """Reward = R_L (negative loss of the action vs. GT)
              + identical-pitch reward
              + rule reward (interval consonance + progression).
    The mutual-information reward is added by the caller.
    a1,a2,a4: (T,B,1) actions; act13: the 13-dim action tensor (log-probs for
    DQN, multinomial counts for PG) as in the official code."""
    chords = batch["chords"]
    T, B = chords.shape[:2]
    g1, g2, g4, g13 = split_gt(chords)
    # negative-loss reward with one-hot actions as "predictions"
    a2oh = F.one_hot(a2.squeeze(-1).long(), 2).float()
    a4oh = F.one_hot(a4.squeeze(-1).long(), 4).float()
    l2 = -a2oh.gather(-1, g2.unsqueeze(-1)).squeeze(-1)
    l4 = -a4oh.gather(-1, g4.unsqueeze(-1)).squeeze(-1)
    l1 = F.binary_cross_entropy(a1.float(), g1, reduction="none").sum(-1)
    l13 = mlcce(act13 / loss13_scale, g13)
    loss_reward = -(l1 + l2 + l4 + l13)

    _, top13 = act13.topk(5)
    gen = decode_actions(a1, a2, a4, top13)
    cid = batch["chord_id"].tolist()
    pitch_diff = torch.tensor([[identical_pitch(gen[t][b], vocab_real[cid[t][b]]) for b in range(B)]
                               for t in range(T)], dtype=torch.float32)

    starts, bars = harmony_window_params(T)
    cond = batch["cond"].cpu()
    cp, cd, cb = cond[..., 0:8].tolist(), cond[..., 8:16].tolist(), cond[..., 16:24].tolist()
    prev = batch["prev"].cpu().int().tolist()
    prev_cache = {}
    rr = np.zeros((T, B), dtype=np.float32)
    for t in range(T):
        s, bp = starts[t], bars[t]
        for b in range(B):
            pk = tuple(prev[t][b])
            pc = prev_cache.get(pk)
            if pc is None:
                pc = prev_cache[pk] = tuple(binary2chord(pk))
            rr[t, b] = rule_reward(tuple(cp[t][b][s:s + 3]), tuple(cd[t][b][s:s + 3]),
                                   cb[t][b][bp], gen[t][b], pc, w_r1, w_r2)
    dev = chords.device
    total = w_l * loss_reward.detach() + w_pitch * pitch_diff.to(dev) + torch.from_numpy(rr).to(dev)
    return total.unsqueeze(-1)


def mutual_reward(a1, a2, a4, act13, mc_out, c_out):
    """log p(c|m) - log p(c) style reward from the pretrained CLSTM (mc) and
    the chord-only LM (c)."""
    _, idx13 = act13.topk(13)
    (m1, m2, m4, m13), (c1, c2, c4, c13) = mc_out[:4], c_out[:4]
    a1 = a1.float()
    mc1 = a1 * m1 + (1 - a1) * (1 - m1)
    cc1 = a1 * c1 + (1 - a1) * (1 - c1)
    mc = torch.log(mc1) + m2.gather(2, a2.long()) + m4.gather(2, a4.long()) + \
        m13.gather(2, idx13).narrow(-1, 0, 4).mean(-1, keepdim=True)
    cc = torch.log(cc1) + c2.gather(2, a2.long()) + c4.gather(2, a4.long()) + \
        c13.gather(2, idx13).narrow(-1, 0, 4).mean(-1, keepdim=True)
    return (mc - cc).detach()
