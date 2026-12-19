"""Song-level evaluation (paper Sec. V): generate chords for 100 test melodies
and compute CHS, CTD, DC, PCS, MCTD, CNR (+ fixed PCS/MCTD and the copy
length used in the plagiarism analysis).

  python evaluate.py --models GT BLSTM CLSTM PG DQN --ckpt_dir ckpt
  python evaluate.py --dataset CF --models DQN --ckpt_dir ckpt     # zero-shot Chinese folk

Test songs are rebuilt from the published 64-note windows; 100 of them are
drawn with random.seed(13), mirroring the official evaluator.
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rlchord.data import safe_load, dataset_paths, reconstruct_songs, infer_bar_length, \
    window_index, pitch_idx, load_oh_types                                                    # noqa: E402
from rlchord.chords import duration2type, action_to_chord, generated_to_order, gt_chord_to_order  # noqa: E402
from rlchord.models import build                                               # noqa: E402
from rlchord.metrics import compute_metrics, compute_metrics_fixed, hist_similarity, \
    merge_chord, revise_bar, CopyIndex                                         # noqa: E402

METRICS = ["CHS", "CTD", "DC", "PCS", "MCTD", "CNR", "PCS_fixed", "MCTD_fixed", "copy_beats"]


def song_inputs(song):
    T = len(song["pitchs"])
    pi = pitch_idx(song["pitchs"])
    D = np.clip(np.array([duration2type(x) for x in song["durations"]]), 0, 11)
    B = np.clip(np.array(song["bars"]), 0, 71)
    idx = window_index(T)
    cond = np.concatenate([pi[idx], D[idx], B[idx]], -1)                     # T,24
    note = np.zeros((T, 133), dtype=np.float32)
    note[np.arange(T), pi] = 1
    note[np.arange(T), 49 + D] = 1
    note[np.arange(T), 61 + B] = 1
    return torch.from_numpy(cond).float(), torch.from_numpy(note)


def oh_to_order(s):
    """one-hot vocabulary string -> metric "order" format (official OH branch:
    no revision / transformation)."""
    c = [int(x) for x in s.strip("[]").split(", ")]
    return [0] if c[0] == 0 else [c[0] - 2] + c[2:]


@torch.no_grad()
def generate_oh(model, name, song, oh_types):
    cond, note = song_inputs(song)
    T, n = cond.shape[0], len(oh_types)
    if name == "BLSTM_OH":
        o, _ = model(cond.unsqueeze(1))
        return [oh_to_order(oh_types[int(o[t, 0].argmax())]) for t in range(T)]
    prev = torch.zeros(n); prev[oh_types.index("[0]")] = 1
    hidden, out = None, []
    for t in range(T):
        o, hidden = model(torch.cat([cond[t], note[t], prev]).view(1, 1, -1), hidden)
        k = int(o[0, 0].argmax())
        out.append(oh_to_order(oh_types[k]))
        prev = torch.zeros(n); prev[k] = 1
    return out


@torch.no_grad()
def generate(model, name, song):
    """official greedy decoding with chord feedback (CLSTM / PG / DQN) or a
    single pass (BLSTM).  returns chords in metric "order" format per note."""
    cond, note = song_inputs(song)
    T = cond.shape[0]
    out = []
    if name == "BLSTM":
        o1, o2, o4, o13, _ = model(cond.unsqueeze(1))
        for t in range(T):
            a1 = int(o1[t, 0, 0] > 0.5)
            real = action_to_chord(a1, int(o2[t, 0].argmax()), int(o4[t, 0].argmax()),
                                   o13[t, 0].topk(5)[1].tolist())
            out.append(generated_to_order(real))
        return out
    prev = torch.zeros(20); prev[0] = 1
    hidden = None
    for t in range(T):
        st = torch.cat([cond[t], note[t], prev]).view(1, 1, -1)
        o1, o2, o4, o13, hidden = model.act(st, hidden)
        a1 = int(o1[0, 0, 0] > 0.5)
        a2, a4 = int(o2[0, 0].argmax()), int(o4[0, 0].argmax())
        top = o13[0, 0].topk(5)[1].tolist()
        prev = torch.zeros(20)
        if a1 == 1:
            out.append([0]); prev[0] = 1
            continue
        prev[1 + a2] = 1; prev[3 + a4] = 1
        order = generated_to_order(action_to_chord(a1, a2, a4, top))
        out.append(order)
        if len(order[1:]) == 3:
            prev[-1] = 1
        for p in order[1:]:
            prev[7 + p] = 1
    return out


def evaluate_songs(chord_lists, songs, gt_hists=None, copy_index=None):
    rows, hists = [], []
    for chords, s in zip(chord_lists, songs):
        bar = infer_bar_length(s)
        c, p, pos, d = revise_bar(chords, s["pitchs"], s["bars"], s["durations"], bar)
        r = {}
        if copy_index is not None:
            r["copy_beats"] = copy_index.query(c, d)
        nc, nd = merge_chord(c, pos, d)
        m = compute_metrics(nc, nd, pos, p, d)
        hists.append(m.pop("hist"))
        r.update(m)
        r.update(compute_metrics_fixed(nc, nd, pos, p, d))
        rows.append(r)
    res = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    if gt_hists is not None:
        res["CHS"] = hist_similarity(gt_hists, hists)
    return res, hists


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--dataset", default="NMD", help="NMD | Wiki | CF")
    ap.add_argument("--train_dataset", default="NMD", help="dataset the models were trained on")
    ap.add_argument("--seq_len", type=int, default=64)
    ap.add_argument("--models", nargs="+", default=["GT", "BLSTM", "CLSTM", "PG", "DQN"])
    ap.add_argument("--ckpt_dir", default="ckpt")
    ap.add_argument("--ckpt_name", default="best.pth")
    ap.add_argument("--test_num", type=int, default=100)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--copy", action="store_true", help="also compute copy length (slow)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--oh_order_seed", type=int, default=None,
                    help="for *_OH_<tag> models: random order of the OH vocabulary (simulates list(set))")
    args = ap.parse_args()

    tr_path, te_path = dataset_paths(args.data_dir, args.dataset, args.seq_len)
    songs = reconstruct_songs(safe_load(te_path))
    songs = [s for s in songs if len(s["pitchs"]) >= 64]
    random.seed(args.seed)
    random.shuffle(songs)
    songs = songs[:args.test_num]
    has_gt = "chords" in songs[0]
    print(f"{args.dataset}: evaluating {len(songs)} songs", flush=True)

    copy_index = None
    if args.copy:
        trp, _ = dataset_paths(args.data_dir, args.train_dataset, args.seq_len)
        tr_songs = reconstruct_songs(safe_load(trp))
        copy_index = CopyIndex([[gt_chord_to_order(c) for c in s["chords"]] for s in tr_songs],
                               [s["durations"] for s in tr_songs])

    gt_hists = None
    results = {}
    if has_gt:
        gt = [[gt_chord_to_order(c) for c in s["chords"]] for s in songs]
        res, gt_hists = evaluate_songs(gt, songs, None, copy_index)
        res["CHS"] = 1.0
        if "GT" in args.models:
            results["GT"] = res
            print("GT", json.dumps(res), flush=True)

    oh_types = load_oh_types(args.data_dir, args.train_dataset)
    for spec in args.models:
        if spec == "GT":
            continue
        # "DQN" or "DQN_noRGT" style specs: architecture = part before the first "_" unless _OH
        if "_OH" in spec:
            name = spec[:spec.index("_OH") + 3]
        else:
            name = spec.split("_")[0]
        model = build(name, args.hidden, len(oh_types or [0]))
        path = os.path.join(args.ckpt_dir, f"{args.train_dataset}-{spec}-{args.seq_len}", args.ckpt_name)
        sd = torch.load(path, map_location="cpu")
        model.load_state_dict(sd.get("model", sd))
        model.eval()
        if name.endswith("_OH"):
            types = oh_types
            if args.oh_order_seed is not None and spec != name:
                # official decoding indexes list(set) whose order depends on the hash seed
                types = list(oh_types)
                random.Random(args.oh_order_seed).shuffle(types)
            gen = [generate_oh(model, name, s, types) for s in songs]
        else:
            gen = [generate(model, name, s) for s in songs]
        name = spec
        res, _ = evaluate_songs(gen, songs, gt_hists, copy_index)
        results[name] = res
        print(name, json.dumps(res), flush=True)

    os.makedirs(args.out, exist_ok=True)
    out_json = os.path.join(args.out, f"{args.dataset}_results.json")
    json.dump(results, open(out_json, "w"), indent=2)
    cols = [m for m in METRICS if any(m in r for r in results.values())]
    lines = ["| model | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for k, r in results.items():
        lines.append(f"| {k} | " + " | ".join(f"{r[c]:.4f}" if c in r else "-" for c in cols) + " |")
    table = "\n".join(lines)
    open(os.path.join(args.out, f"{args.dataset}_results.md"), "w").write(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
