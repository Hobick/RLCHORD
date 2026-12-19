"""Data loading.

The official repo ships the NMD (Nottingham) training/test sets and the Chinese
folk (CF) melodies as pickled lists of 64/128-note windows (stride 8).  This
module

  * loads them with a restricted unpickler (no code execution),
  * pre-computes every tensor the networks need, fully vectorised (the
    official code rebuilds Python lists for every batch, which is ~50x slower),
  * reconstructs complete songs from the overlapping windows for song-level
    evaluation (the official evaluator reads the original test MIDI files,
    which are not published; stitching windows recovers the same note/chord
    sequences minus at most the last <=8 notes of each song).
"""
import os
import pickle
import numpy as np
import torch

from .chords import chord_revise, chord2binary, duration2type

COND_WIN = 8


# ---------------------------------------------------------------- safe IO
class _SafeUnpickler(pickle.Unpickler):
    _ok = {("builtins", n) for n in ("set", "frozenset", "list", "dict", "tuple",
                                       "int", "float", "str", "bool")}

    def find_class(self, module, name):
        if (module, name) in self._ok:
            import builtins
            return getattr(builtins, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def safe_load(path):
    with open(path, "rb") as f:
        return _SafeUnpickler(f).load()


# ---------------------------------------------------------------- paths
def dataset_paths(data_dir, dataset="NMD", seq_len=64):
    d = os.path.join(data_dir, f"slide_win{seq_len}_stride8")
    names = {
        ("NMD", 64): ("NMD_train_104423.data", "NMD_test_7962.data"),
        ("NMD", 128): ("NMD_train_58425.data", "NMD_test_3894.data"),
        ("Wiki", 64): ("Wiki_train_202119.data", "Wiki_test_19751.data"),
        ("Wiki", 128): ("Wiki_train_88775.data", "Wiki_test_8295.data"),
    }
    if dataset == "CF":
        return None, os.path.join(d, "CF_8519.data")
    tr, te = names[(dataset, seq_len)]
    return os.path.join(d, tr), os.path.join(d, te)


# ---------------------------------------------------------------- tensors
def window_index(T, w=COND_WIN):
    """Start index of the melody-condition window for every step t (official
    rule: centred window, clamped at both ends)."""
    starts = []
    for t in range(T):
        if t - w / 2 >= 0 and t + w / 2 - 1 < T:
            s = int(t - w / 2)
        elif t - w / 2 < 0:
            s = 0
        else:
            s = int(T - w)
        starts.append(s)
    starts = np.array(starts)
    return starts[:, None] + np.arange(w)[None, :]          # (T, w)


def pitch_idx(p):
    p = np.asarray(p)
    out = np.where(p == 0, 0, p - 47)
    return np.clip(out, 0, 48)


class ChordVocab:
    """Caches the per-chord conversions (there are only ~100 distinct chords).
    oh_types: list of chord strings of the one-hot (OH) vocabulary
    (NMD_chord_type_116.data / Wiki_chord_type_310.data)."""

    def __init__(self, oh_types=None):
        self.mh, self.real, self.oh, self.ids = [], [], [], {}
        self.oh_types = oh_types
        self.oh_index = {s: i for i, s in enumerate(oh_types)} if oh_types else None

    def add(self, raw):
        key = tuple(raw)
        if key not in self.ids:
            rev = chord_revise(list(raw))
            self.ids[key] = len(self.mh)
            self.mh.append(chord2binary(rev))
            self.real.append(tuple([rev[0] - 2] + rev[1:]))
            self.oh.append(self.oh_index.get(str(rev), -1) if self.oh_index else -1)
        return self.ids[key]

    @property
    def oh_start(self):
        return self.oh_index["[0]"]


def tensorize(windows, vocab=None, with_chords=True):
    """windows: list of dicts with pitchs/durations/bars(/chords).
    Returns a dict of numpy arrays (N, T, ...)."""
    N, T = len(windows), len(windows[0]["pitchs"])
    P = np.array([w["pitchs"] for w in windows], dtype=np.int64)
    D = np.array([[duration2type(x) for x in w["durations"]] for w in windows], dtype=np.int64)
    D = np.clip(D, 0, 11)
    B = np.clip(np.array([w["bars"] for w in windows], dtype=np.int64), 0, 71)
    pi = pitch_idx(P)
    idx = window_index(T)
    out = {
        "cond_p": pi[:, idx], "cond_d": D[:, idx], "cond_b": B[:, idx],   # (N,T,8)
        "note_p": pi, "note_d": D, "note_b": B,                           # (N,T)
    }
    if with_chords:
        vocab = vocab or ChordVocab()
        cid = np.array([[vocab.add(c) for c in w["chords"]] for w in windows], dtype=np.int64)
        out["chord_id"] = cid
        out["vocab"] = vocab
    return out


def load_oh_types(data_dir, dataset):
    n = {"NMD": 116, "Wiki": 310}.get(dataset)
    p = os.path.join(data_dir, f"{dataset}_chord_type_{n}.data")
    return sorted(safe_load(p)) if n and os.path.exists(p) else None


def load_split(data_dir, dataset, seq_len, cache_dir=None, vocab=None):
    tr_path, te_path = dataset_paths(data_dir, dataset, seq_len)
    vocab = vocab or ChordVocab(load_oh_types(data_dir, dataset))
    res = {}
    for name, p in (("train", tr_path), ("test", te_path)):
        if p is None:
            continue
        cache = None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            cache = os.path.join(cache_dir, f"{dataset}_{seq_len}_{name}_raw.npz")
        wins = safe_load(p)
        res[name] = tensorize(wins, vocab, with_chords=(dataset != "CF"))
        res[name + "_windows"] = wins
    res["vocab"] = vocab
    return res


class Batcher:
    """Builds model inputs for a batch of window indices, on `device`.

    state  (T, B, 177) = [cond_p(8) cond_d(8) cond_b(8) | onehot pitch 49,
                          dur 12, pos 72 | previous chord multi-hot 20]
    exactly the layout expected by the official models (time-major)."""

    def __init__(self, split, vocab, device):
        self.s = split
        self.device = device
        self.mh_table = torch.tensor(np.array(vocab.mh), dtype=torch.float32)
        self.vocab = vocab
        self.start = torch.zeros(20)
        self.start[0] = 1
        self.oh = vocab.oh_types is not None and all(i >= 0 for i in vocab.oh)
        if self.oh:
            self.oh_table = torch.tensor(vocab.oh, dtype=torch.long)

    def melody_inputs(self, idx):
        s = self.s
        cond = np.concatenate([s["cond_p"][idx], s["cond_d"][idx], s["cond_b"][idx]], -1)  # B,T,24
        cond = torch.from_numpy(cond).transpose(0, 1)                                    # T,B,24
        np_ = torch.from_numpy(s["note_p"][idx]).T
        nd = torch.from_numpy(s["note_d"][idx]).T
        nb = torch.from_numpy(s["note_b"][idx]).T
        note = torch.cat([torch.nn.functional.one_hot(np_, 49),
                          torch.nn.functional.one_hot(nd, 12),
                          torch.nn.functional.one_hot(nb, 72)], -1).float()              # T,B,133
        return cond, note

    def __call__(self, idx):
        cond, note = self.melody_inputs(idx)
        cid = torch.from_numpy(self.s["chord_id"][idx]).T                                # T,B
        chords = self.mh_table[cid]                                                     # T,B,20
        prev = torch.cat([self.start.expand(1, chords.shape[1], 20), chords[:-1]], 0)
        state = torch.cat([cond.float(), note, prev], -1)
        out = {"state": state.to(self.device), "cond": cond.to(self.device),
               "note_pos": note[..., 61:].to(self.device),
               "chords": chords.to(self.device), "prev": prev.to(self.device),
               "chord_id": cid, "idx": idx}
        if self.oh:
            tgt = self.oh_table[cid]                                                    # T,B
            n = len(self.vocab.oh_types)
            prev_oh = torch.cat([torch.full((1, tgt.shape[1]), self.vocab.oh_start), tgt[:-1]], 0)
            out["oh_target"] = tgt.to(self.device)
            out["state_oh"] = torch.cat([cond.float(), note,
                                         torch.nn.functional.one_hot(prev_oh, n).float()], -1).to(self.device)
        return out


# ---------------------------------------------------------------- songs
def reconstruct_songs(windows, stride=8):
    """Stitch overlapping windows (stride 8) back into full songs."""
    keys = [k for k in ("pitchs", "durations", "bars", "chords") if k in windows[0]]
    songs, cur = [], None
    for w in windows:
        if cur is not None:
            ov = len(w["pitchs"]) - stride
            same = all(cur[k][len(cur[k]) - ov:] == w[k][:ov] for k in keys)
            if same:
                for k in keys:
                    cur[k].extend(w[k][ov:])
                continue
            songs.append(cur)
        cur = {k: list(w[k]) for k in keys}
    if cur is not None:
        songs.append(cur)
    return songs


def infer_bar_length(song):
    """Bar length in ticks (24 ticks / quarter) from within-bar positions.
    positions are stored //2 in the windows."""
    best, best_score = 96, -1
    pos = [b * 2 for b in song["bars"]]
    dur = song["durations"]
    for L in (48, 72, 96, 120, 144, 168, 192, 36, 60, 84, 108):
        if max(pos) >= L:
            continue
        ok = sum(1 for i in range(len(pos) - 1) if (pos[i] + dur[i]) % L == pos[i + 1])
        if ok > best_score:
            best, best_score = L, ok
    return best
