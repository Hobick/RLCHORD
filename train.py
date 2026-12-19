"""Training for every model of RL-Chord.

  supervised : CLSTM, BLSTM, Mutual         (MLE, SGD momentum .9, lr 1e-3, bs 64)
  RL         : DQN  (DQN-Chord, the paper's main model), PG (PG-Chord baseline)

Examples
  python train.py --model CLSTM  --epochs 100
  python train.py --model Mutual --epochs 100
  python train.py --model DQN --init ckpt/NMD-CLSTM-64/best.pth \
                  --mutual_mc ckpt/NMD-CLSTM-64/best.pth --mutual_c ckpt/NMD-Mutual-64/best.pth
Hyper-parameters default to the official ones.  --max_batches / --time_budget
let you run a shortened schedule (used for the CPU smoke run).

Pause / resume: Ctrl+C, --stop_at HH:MM or a PAUSE file stop the run after the
current batch and save everything to <ckdir>/resume.pth; running the same
command again continues from that batch (see rlchord/checkpoint.py).
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rlchord.data import load_split, Batcher                       # noqa: E402
from rlchord.models import build                                  # noqa: E402
from rlchord.losses import mle_loss, compute_rewards, mutual_reward  # noqa: E402
from rlchord.checkpoint import (Pauser, Clock, atomic_save, rng_state, set_rng_state,  # noqa: E402
                                EXIT_PAUSED, RESUME_FILE, DONE_FILE)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["CLSTM", "BLSTM", "Mutual", "DQN", "PG", "CLSTM_OH", "BLSTM_OH"])
    p.add_argument("--data_dir", default="data")
    p.add_argument("--dataset", default="NMD")
    p.add_argument("--seq_len", type=int, default=64)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--out", default="ckpt")
    p.add_argument("--init", default=None, help="initialise RL policy from a CLSTM checkpoint")
    p.add_argument("--mutual_mc", default=None, help="pretrained CLSTM for the mutual reward")
    p.add_argument("--mutual_c", default=None, help="pretrained Mutual (chord LM) checkpoint")
    p.add_argument("--resume", default=None, help="start from weights of a best/last.pth "
                   "(a paused run in the same folder is continued automatically, no flag needed)")
    p.add_argument("--reset_optim", action="store_true", help="with --resume: load weights only")
    p.add_argument("--oh_official_targets", action="store_true",
                   help="OH models: reproduce the official target bug (argmax of the 20-d multi-hot)")
    p.add_argument("--tag", default="", help="suffix for the checkpoint dir (e.g. ablations)")
    p.add_argument("--optim", default="sgd", choices=["sgd", "adam"],
                   help="sgd = paper/official; adam = faster convergence for limited compute")
    p.add_argument("--weight_decay", type=float, default=0.0, help="L2 regularisation (paper: used, value not given)")
    # reward ablations (Table IX)
    p.add_argument("--no_rgt", action="store_true", help="drop ground-truth reward (neg. loss + identical pitch)")
    p.add_argument("--no_rh", action="store_true", help="drop harmony (interval consonance) reward")
    p.add_argument("--no_rcp", action="store_true", help="drop chord-progression reward")
    # RL hyper-parameters (official values)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--beta", type=float, default=0.7, help="RL/MLE mixing weight")
    p.add_argument("--target_n", type=int, default=3)
    p.add_argument("--entropy_c", type=float, default=0.001)
    p.add_argument("--pg_ramp_steps", type=int, default=0,
                   help="PG only: ramp beta 0->0.7 over N batches (shortened version of the 30-epoch ramp)")
    p.add_argument("--pg_fixed_beta", type=float, default=None,
                   help="PG only: constant beta instead of the official 0->0.7 ramp over 30 epochs")
    # budget controls
    p.add_argument("--max_batches", type=int, default=0, help="batches per epoch (0 = all)")
    p.add_argument("--test_batches", type=int, default=0, help="test batches per eval (0 = all)")
    p.add_argument("--eval_every", type=int, default=1000, help="RL: batches between test evals")
    p.add_argument("--time_budget", type=float, default=0, help="stop after N minutes (0 = off)")
    p.add_argument("--threads", type=int, default=0)
    # pause / resume
    p.add_argument("--stop_at", default=None, help="pause automatically at this local time, e.g. 08:00")
    p.add_argument("--save_every", type=float, default=10.0, help="minutes between automatic resume saves")
    p.add_argument("--fresh", action="store_true", help="ignore a saved resume.pth and start this run over")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def make_opt(args, model):
    if args.optim == "adam":
        return torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    return torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)


def load_ckpt(model, path, strict=True):
    sd = torch.load(path, map_location="cpu")
    sd = sd.get("model", sd)
    missing, unexpected = model.load_state_dict(sd, strict=strict)
    return missing, unexpected


# ------------------------------------------------------------------ supervised
OH_OFFICIAL = False


def sup_forward(model, name, b):
    if name in ("CLSTM_OH", "BLSTM_OH"):
        o, _ = model(b["state_oh"]) if name == "CLSTM_OH" else model(b["cond"])
        # official LSTM_train.py (OH branch) takes topk(1) of the 20-d multi-hot
        # chord as the class index; --oh_official_targets reproduces that bug
        tgt = b["chords"].argmax(-1) if OH_OFFICIAL else b["oh_target"]
        return F.nll_loss(o.flatten(0, 1), tgt.flatten(), reduction="none").view(o.shape[:2]).mean(1).sum()
    if name == "CLSTM":
        out = model(b["state"])
    elif name == "BLSTM":
        out = model(b["cond"])
    else:  # Mutual: bar position one-hot + previous chord
        out = model(torch.cat([b["note_pos"], b["prev"]], -1))
    return mle_loss(*out[:4], b["chords"])


def _batches_per_epoch(args, n):
    return n // args.batch_size if not args.max_batches else min(args.max_batches, n // args.batch_size)


def run_supervised(args, model, opt, data, batcher_tr, batcher_te, ckdir, log, pauser, st=None):
    n_tr, n_te = len(data["train"]["note_p"]), len(data["test"]["note_p"])
    bs = args.batch_size
    # ---- training state (restored from resume.pth when continuing)
    S = {"epoch": args.start_epoch, "batch": 0, "perm": None, "tot": 0.0,
         "best": 1e9, "last": 0.0, "lr": args.lr, "lr_cnt": 0, "train_seconds": 0.0}
    if st is not None:
        S.update({k: st[k] for k in S if k in st})
        set_rng_state(st["rng"])
        print(f"[resume] epoch {S['epoch']} batch {S['batch']}, "
              f"{S['train_seconds']/60:.1f} min trained so far, best test loss {S['best']:.3f}", flush=True)
    clock = Clock(S["train_seconds"])

    def save_resume(finished=False):
        S["train_seconds"] = clock.seconds()
        atomic_save({"kind": "supervised", "model": model.state_dict(), "optimizer": opt.state_dict(),
                     "rng": rng_state(), "finished": finished, "args": vars(args), **S},
                    os.path.join(ckdir, RESUME_FILE))

    over_budget = lambda: args.time_budget and clock.minutes() > args.time_budget  # noqa: E731
    while S["epoch"] < args.epochs:
        ep = S["epoch"]
        model.train()
        if S["perm"] is None:
            S["perm"] = np.random.permutation(n_tr)
        perm, nb = S["perm"], _batches_per_epoch(args, n_tr)
        while S["batch"] < nb:
            i = S["batch"]
            b = batcher_tr(perm[i * bs:(i + 1) * bs])
            loss = sup_forward(model, args.model, b)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            S["tot"] += loss.item()
            S["batch"] += 1
            if S["batch"] % 200 == 0:
                print(f"ep {ep} {S['batch']}/{nb} train {S['tot']/S['batch']:.3f}  {clock.minutes():.1f} min", flush=True)
            if over_budget():
                break
            if pauser.should_stop():
                save_resume()
                return "paused"
            if pauser.due_for_save():
                save_resume()
        # ---- end of epoch: test loss, official LR schedule, checkpoints
        n_done = max(S["batch"], 1)
        model.eval()
        te, nt = 0.0, n_te // bs if not args.test_batches else min(args.test_batches, n_te // bs)
        with torch.no_grad():
            for i in range(nt):
                te += sup_forward(model, args.model, batcher_te(np.arange(i * bs, (i + 1) * bs))).item()
        tr_avg, te_avg = S["tot"] / n_done, te / max(nt, 1)
        rec = {"epoch": ep, "train_loss": tr_avg, "test_loss": te_avg, "lr": S["lr"], "minutes": clock.minutes()}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()
        # official LR schedule: decay after >10 consecutive test-loss increases
        if te_avg > S["last"]:
            if S["lr_cnt"] < 10:
                S["lr_cnt"] += 1
            else:
                S["lr"] = S["lr"] / 2 if S["lr"] < 1e-3 else S["lr"] / 10
                for g in opt.param_groups:
                    g["lr"] = S["lr"]
        else:
            S["lr_cnt"] = 0
        S["last"] = te_avg
        state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": ep}
        torch.save(state, os.path.join(ckdir, "last.pth"))
        if te_avg < S["best"]:
            S["best"] = te_avg
            torch.save(state, os.path.join(ckdir, "best.pth"))
        S.update(epoch=ep + 1, batch=0, perm=None, tot=0.0)
        if over_budget():
            break
        save_resume()
        if pauser.should_stop():
            return "paused"
    save_resume(finished=True)
    return "finished"


# ------------------------------------------------------------------------ RL
def rollout(args, policy, mc, cmodel, b, vocab_real, train=True):
    """Shared by DQN and PG: run the policy, pick actions, compute MLE loss and
    rewards (official sample_batch_data)."""
    policy.train(train)
    T, B = b["state"].shape[:2]
    o1, o2, o4, o13, hidden = policy.act(b["state"])
    mle = mle_loss(o1, o2, o4, o13, b["chords"])
    with torch.no_grad():
        # official quirk: the mutual nets are started from the policy's final hidden state
        mc_out = mc(b["state"], tuple(h.detach() for h in hidden))
        c_out = cmodel(torch.cat([b["note_pos"], b["prev"]], -1), tuple(h for h in mc_out[4]))
    if args.model == "DQN":
        a1 = (o1 > 0.5).float().detach()
        a2 = o2.topk(1)[1]
        a4 = o4.topk(1)[1]
        act13 = o13.detach()
        dist = None
    else:  # PG: official code feeds log-probs as "probs" (normalised by torch); kept as-is
        from torch.distributions import Bernoulli, Categorical, Multinomial
        d1 = Bernoulli(o1, validate_args=False)
        d2 = Categorical(probs=o2, validate_args=False)
        d4 = Categorical(probs=o4, validate_args=False)
        d13 = Multinomial(1000, probs=o13, validate_args=False)
        a1 = d1.sample().detach()
        a2 = d2.sample().unsqueeze(-1).detach()
        a4 = d4.sample().unsqueeze(-1).detach()
        act13 = d13.sample().detach()
        dist = (d1, d2, d4, d13)
    with torch.no_grad():
        r = compute_rewards(b, vocab_real, a1, a2, a4, act13,
                            w_l=0.0 if args.no_rgt else 1.0, w_pitch=0.0 if args.no_rgt else 1.0,
                            w_r1=0.0 if args.no_rh else 1.0, w_r2=0.0 if args.no_rcp else 1.0)
        r = r + mutual_reward(a1, a2, a4, act13, mc_out, c_out)
    return (o1, o2, o4, o13), (a1, a2, a4, act13), r, mle, dist


def dqn_update(args, cur, tgt, b, acts, r, mle, opt):
    a1, a2, a4, act13 = acts
    T = b["state"].shape[0]
    r = r[:T - 1] / 100
    a13 = act13.topk(4)[1][:T - 1]
    q1, q2, q4, q13, _ = cur(b["state"][:T - 1], per_step=True)
    with torch.no_grad():
        n1, n2, n4, n13, _ = tgt(b["state"][1:], per_step=True)
    qv2 = q2.gather(2, a2[:T - 1].long())
    qv4 = q4.gather(2, a4[:T - 1].long())
    qv13 = q13.gather(2, a13)
    e1 = r + args.gamma * n1
    e2 = r + args.gamma * n2.topk(1)[0]
    e4 = r + args.gamma * n4.topk(1)[0]
    e13 = r + args.gamma * n13.topk(4)[0]
    loss1 = (q1 - e1).pow(2).squeeze(-1).mean(1).sum()
    loss2 = (qv2 - e2).pow(2).squeeze(-1).mean(1).sum()
    loss4 = (qv4 - e4).pow(2).squeeze(-1).mean(1).sum()
    loss13 = (qv13 - e13).mean(-1).pow(2).mean(1).sum()
    rl = loss1 + loss2 + loss4 + loss13
    loss = args.beta * rl + (1 - args.beta) * mle
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(cur.parameters(), 10)
    opt.step()
    cur.reset_noise()
    tgt.reset_noise()
    return rl.item()


def pg_update(args, model, b, acts, r, mle, opt, epoch):
    a1, a2, a4, act13 = acts
    # discounted, normalised returns (official compute_returns)
    ret, run = [], torch.zeros_like(r[0])
    for t in reversed(range(r.shape[0])):
        run = run * args.gamma + r[t]
        ret.insert(0, run)
    ret = torch.stack(ret)
    ret = (ret - ret.mean()) / ret.std()
    from torch.distributions import Bernoulli, Categorical, Multinomial
    o1, o2, o4, o13, _ = model(b["state"])
    d1 = Bernoulli(o1, validate_args=False)
    d2 = Categorical(probs=o2, validate_args=False)
    d4 = Categorical(probs=o4, validate_args=False)
    d13 = Multinomial(1000, probs=o13, validate_args=False)
    lp = d1.log_prob(a1) + d2.log_prob(a2.squeeze(-1)).unsqueeze(-1) + \
        d4.log_prob(a4.squeeze(-1)).unsqueeze(-1) + d13.log_prob(act13).unsqueeze(-1)
    rl = -(lp * ret).sum(0).mean()
    rl = rl - args.entropy_c * (d1.entropy().mean() + d2.entropy().mean() + d4.entropy().mean())
    if args.pg_fixed_beta is not None:
        beta = args.pg_fixed_beta
    elif args.pg_ramp_steps:
        beta = 0.7 * min(1.0, args._step / args.pg_ramp_steps)
    else:  # official ramp
        beta = 0.0233 * epoch if epoch < 30 else 0.7
    loss = beta * rl + (1 - beta) * mle
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 5)
    opt.step()
    return rl.item()


def run_rl(args, data, batcher_tr, batcher_te, ckdir, log, device, pauser, st=None):
    vocab_real = data["vocab"].real
    cur = build(args.model, args.hidden).to(device)
    if args.init and st is None:
        miss, _ = load_ckpt(cur, args.init, strict=False)
        print("initialised from", args.init, "| new params:", len(miss))
    mc = build("CLSTM", args.hidden).to(device)
    cm = build("Mutual", args.hidden).to(device)
    if args.mutual_mc:
        load_ckpt(mc, args.mutual_mc)
    if args.mutual_c:
        load_ckpt(cm, args.mutual_c)
    mc.eval(); cm.eval()
    tgt = None
    if args.model == "DQN":
        tgt = build("DQN", args.hidden).to(device)
        tgt.load_state_dict(cur.state_dict())
    opt = make_opt(args, cur)
    if args.resume and st is None:          # old-style: weights (+optimizer) only
        old = torch.load(args.resume, map_location="cpu")
        cur.load_state_dict(old["model"]); opt.load_state_dict(old["optimizer"])
        if tgt is not None:
            tgt.load_state_dict(cur.state_dict())
    n_tr, n_te = len(data["train"]["note_p"]), len(data["test"]["note_p"])
    bs = args.batch_size
    S = {"epoch": args.start_epoch, "batch": 0, "perm": None, "step": 0, "best": -1e9, "train_seconds": 0.0}
    if st is not None:
        cur.load_state_dict(st["model"]); opt.load_state_dict(st["optimizer"])
        if tgt is not None:
            tgt.load_state_dict(st["target"])
        S.update({k: st[k] for k in S if k in st})
        set_rng_state(st["rng"])
        print(f"[resume] epoch {S['epoch']} batch {S['batch']} step {S['step']}, "
              f"{S['train_seconds']/60:.1f} min trained so far, best test reward {S['best']:.3f}", flush=True)
    clock = Clock(S["train_seconds"])

    def save_resume(finished=False):
        S["train_seconds"] = clock.seconds()
        atomic_save({"kind": "rl", "model": cur.state_dict(), "optimizer": opt.state_dict(),
                     "target": tgt.state_dict() if tgt is not None else None,
                     "rng": rng_state(), "finished": finished, "args": vars(args), **S},
                    os.path.join(ckdir, RESUME_FILE))

    def evaluate():
        nt = n_te // bs if not args.test_batches else min(args.test_batches, n_te // bs)
        R, M = 0.0, 0.0
        for i in range(nt):
            b = batcher_te(np.arange(i * bs, (i + 1) * bs))
            with torch.no_grad():
                _, _, r, mle, _ = rollout(args, cur, mc, cm, b, vocab_real, train=False)
            R += (r[:-1] / 100).sum(0).mean().item()
            M += mle.item()
        return R / nt, M / nt

    def snapshot():
        return {"model": cur.state_dict(), "optimizer": opt.state_dict(), "epoch": S["epoch"], "step": S["step"]}

    over_budget = lambda: args.time_budget and clock.minutes() > args.time_budget  # noqa: E731
    acc = {"rl": 0.0, "mle": 0.0, "reward": 0.0}
    result = "finished"
    while S["epoch"] < args.epochs and result == "finished":
        ep = S["epoch"]
        if S["perm"] is None:
            S["perm"] = np.random.permutation(n_tr)
        perm, nb = S["perm"], _batches_per_epoch(args, n_tr)
        stop_budget = False
        while S["batch"] < nb:
            i = S["batch"]
            b = batcher_tr(perm[i * bs:(i + 1) * bs])
            _, acts, r, mle, _ = rollout(args, cur, mc, cm, b, vocab_real, train=True)
            if args.model == "DQN":
                rl = dqn_update(args, cur, tgt, b, acts, r, mle, opt)
            else:
                args._step = S["step"]
                rl = pg_update(args, cur, b, acts, r, mle, opt, ep)
            S["step"] += 1
            S["batch"] += 1
            step = S["step"]
            acc["rl"] += rl; acc["mle"] += mle.item(); acc["reward"] += (r[:-1] / 100).sum(0).mean().item()
            if tgt is not None and step % args.target_n == 0:
                tgt.load_state_dict(cur.state_dict())
            if step % 50 == 0:
                print(f"ep {ep} {S['batch']}/{nb} reward {acc['reward']/50:.3f} rl {acc['rl']/50:.3f} "
                      f"mle {acc['mle']/50:.3f}  {clock.minutes():.1f} min", flush=True)
                acc = {k2: 0.0 for k2 in acc}
            if step % args.eval_every == 0:
                tr, tm = evaluate()
                rec = {"epoch": ep, "step": step, "test_reward": tr, "test_mle": tm, "minutes": clock.minutes()}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n"); log.flush()
                torch.save(snapshot(), os.path.join(ckdir, "last.pth"))
                if tr > S["best"]:
                    S["best"] = tr
                    torch.save(snapshot(), os.path.join(ckdir, "best.pth"))
            if over_budget():
                stop_budget = True
                break
            if pauser.should_stop():
                result = "paused"
                break
            if pauser.due_for_save():
                save_resume()
        torch.save(snapshot(), os.path.join(ckdir, "last.pth"))
        if result == "paused":
            save_resume()
            return "paused"
        if stop_budget:
            break
        S.update(epoch=ep + 1, batch=0, perm=None)
        save_resume()
    if not os.path.exists(os.path.join(ckdir, "best.pth")):
        torch.save(snapshot(), os.path.join(ckdir, "best.pth"))
    save_resume(finished=True)
    return "finished"


def main():
    args = get_args()
    global OH_OFFICIAL
    OH_OFFICIAL = args.oh_official_targets
    if args.threads:
        torch.set_num_threads(args.threads)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckdir = os.path.join(args.out, f"{args.dataset}-{args.model}{args.tag}-{args.seq_len}")
    os.makedirs(ckdir, exist_ok=True)
    resume_path = os.path.join(ckdir, RESUME_FILE)

    # ---- continue automatically if this run was paused before
    st = None
    if args.fresh:
        for f in (resume_path, os.path.join(ckdir, DONE_FILE)):
            if os.path.exists(f):
                os.replace(f, f + ".old")
    elif os.path.exists(resume_path):
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        if st.get("finished"):
            print(f"[resume] {ckdir} is already finished (use --fresh to train again)")
            return 0
    pauser = Pauser(args.stop_at, [os.path.join(ckdir, "PAUSE"), os.path.join(args.out, "PAUSE")],
                    args.save_every)
    if pauser.should_stop():
        print(f"[pause] not starting: {pauser.requested} (delete the PAUSE file to continue)")
        return EXIT_PAUSED

    data = load_split(args.data_dir, args.dataset, args.seq_len)
    btr = Batcher(data["train"], data["vocab"], device)
    bte = Batcher(data["test"], data["vocab"], device)
    log = open(os.path.join(ckdir, "log.jsonl"), "a")
    log.write(json.dumps({"args": vars(args), "resumed": st is not None}) + "\n")
    args.start_epoch = 0
    if args.model in ("CLSTM", "BLSTM", "Mutual", "CLSTM_OH", "BLSTM_OH"):
        model = build(args.model, args.hidden, len(data["vocab"].oh_types or [0])).to(device)
        opt = make_opt(args, model)
        if st is not None:
            model.load_state_dict(st["model"]); opt.load_state_dict(st["optimizer"])
        elif args.resume:                       # old-style: start from a best/last.pth
            old = torch.load(args.resume, map_location="cpu")
            model.load_state_dict(old["model"])
            if not args.reset_optim:
                opt.load_state_dict(old["optimizer"])
                args.start_epoch = old["epoch"] + 1
        result = run_supervised(args, model, opt, data, btr, bte, ckdir, log, pauser, st)
    else:
        result = run_rl(args, data, btr, bte, ckdir, log, device, pauser, st)

    if result == "paused":
        print(f"[pause] saved to {resume_path} ({pauser.requested}). "
              f"Run the same command again to continue.", flush=True)
        return EXIT_PAUSED
    open(os.path.join(ckdir, DONE_FILE), "w").write("finished\n")
    print(f"[done] {ckdir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
