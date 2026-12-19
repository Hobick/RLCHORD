"""Objective metrics of the paper.

`compute_metrics` is a verbatim port of chord_metrics.compute_metrics from the
official repo: the paper's numbers were produced by it, including its quirks:
  * MCTD = |sum(centroid diff)| (not an L2 norm) and is not duration weighted
  * PCS / MCTD index durations with the in-segment note index
  * DC (`CTnCTR` in the code) counts bars whose notes are all non-chord tones
`compute_metrics_fixed` gives textbook versions of PCS and MCTD for reference.
NB: the official caller unpacks the return tuple in the wrong order (CHS, CTD,
CTnCTR, PCS, MCTD, CNR) so its printed labels are permuted; here everything is
returned by name.
"""
import math
import numpy as np

_F = {9: [1.0, 0.0], 2: [math.cos(math.pi / 6), math.sin(math.pi / 6)],
      7: [math.cos(2 * math.pi / 6), math.sin(2 * math.pi / 6)], 0: [0.0, 1.0],
      5: [math.cos(4 * math.pi / 6), math.sin(4 * math.pi / 6)],
      10: [math.cos(5 * math.pi / 6), math.sin(5 * math.pi / 6)], 3: [-1.0, 0.0],
      8: [math.cos(7 * math.pi / 6), math.sin(7 * math.pi / 6)],
      1: [math.cos(8 * math.pi / 6), math.sin(8 * math.pi / 6)], 6: [0.0, -1.0],
      11: [math.cos(10 * math.pi / 6), math.sin(10 * math.pi / 6)],
      4: [math.cos(11 * math.pi / 6), math.sin(11 * math.pi / 6)]}
_MIN = {3: [1.0, 0.0], 7: [1.0, 0.0], 11: [1.0, 0.0], 0: [0.0, 1.0], 4: [0.0, 1.0], 8: [0.0, 1.0],
        1: [-1.0, 0.0], 5: [-1.0, 0.0], 9: [-1.0, 0.0], 2: [0.0, -1.0], 6: [0.0, -1.0], 10: [0.0, -1.0]}
_c7, _s7 = math.cos(7 * math.pi / 6), math.sin(7 * math.pi / 6)
_c11, _s11 = math.cos(11 * math.pi / 6), math.sin(11 * math.pi / 6)
_MAJ = {0: [0.0, 1.0], 3: [0.0, 1.0], 6: [0.0, 1.0], 9: [0.0, 1.0],
        2: [_c7, _s7], 5: [_c7, _s7], 8: [_c7, _s7], 11: [_c7, _s7],
        1: [_c11, _s11], 4: [_c11, _s11], 7: [_c11, _s11], 10: [_c11, _s11]}


def tonal_centroid(notes):
    f, mi, ma = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]
    if notes:
        for n in notes:
            for i in range(2):
                f[i] += _F[n][i]
                mi[i] += _MIN[n][i]
                ma[i] += 0.5 * _MAJ[n][i]
        for i in range(2):
            f[i] /= len(notes); mi[i] /= len(notes); ma[i] /= len(notes)
    return f + mi + ma


_INTERVAL2TYPE = {"[4, 3]": 0, "[3, 4]": 1, "[3, 3]": 2, "[4, 4]": 3, "[3, 5]": 4, "[4, 5]": 5,
                  "[3, 6]": 6, "[5, 4]": 7, "[5, 3]": 8, "[6, 3]": 9, "[4, 3, 4]": 10, "[4, 3, 3]": 11,
                  "[3, 4, 4]": 12, "[3, 4, 3]": 13, "[3, 3, 4]": 14, "[3, 3, 3]": 15, "[3, 4, 1]": 16,
                  "[3, 3, 2]": 17, "[4, 4, 1]": 18, "[4, 3, 2]": 19, "[3, 4, 2]": 20, "[4, 1, 4]": 21,
                  "[3, 2, 4]": 22, "[4, 1, 3]": 23, "[3, 2, 3]": 24, "[4, 2, 3]": 25, "[1, 4, 3]": 26,
                  "[2, 4, 3]": 27, "[1, 3, 4]": 28, "[2, 3, 4]": 29, "[2, 3, 3]": 30, "[0]": -1}


def _intervals(chord):
    if len(chord) <= 1:
        return [0]
    o = chord[1:]
    return [(o[i + 1] - o[i]) if o[i + 1] - o[i] > 0 else o[i + 1] - o[i] + 12 for i in range(len(o) - 1)]


def _segments(chords, chord_dur, melody_position, melody_note, melody_duration):
    chord_zip, melody_zip, mdur_zip, bar_zip, seg_dur_zip = [], [], [], [], []
    ci, mi = 0, 0
    while ci < len(chords):
        chord_zip.append(chords[ci] if len(chords[ci]) == 1 else chords[ci][1:])
        dsum, cm, md, true_d = 0, [], [], []
        while mi < len(melody_note):
            dsum += melody_duration[mi]
            cm.append(-1 if melody_note[mi] == 0 else melody_note[mi] % 12)
            md.append(melody_duration[mi] / 2)
            mi += 1
            if dsum == chord_dur[ci]:
                break
        s = e = ci                       # official: chord index used as a note index
        while s > 0:
            if melody_position[s] <= melody_position[s - 1]:
                break
            s -= 1
        while e < len(melody_note) - 1:
            if melody_position[e] >= melody_position[e + 1]:
                break
            e += 1
        bar_zip.append([x % 12 for x in melody_note[s:e + 1]])
        melody_zip.append(cm)
        mdur_zip.append(melody_duration)  # official: whole-song duration list
        seg_dur_zip.append(md)            # correct per-segment durations (fixed metrics)
        ci += 1
    return chord_zip, melody_zip, mdur_zip, bar_zip, seg_dur_zip


def compute_metrics(chords, chord_dur, melody_position, melody_note, melody_duration, chord_num=31):
    """official metric code. returns dict(hist, CNR, CTD, DC, PCS, MCTD)"""
    types = [_INTERVAL2TYPE[str(_intervals(c))] for c in chords]
    hist = np.zeros(chord_num, dtype=np.int64)
    for t in types:
        if t != -1:
            hist[t] += 1
    # CTD
    y, n = 0.0, len(chords) - 1
    for i in range(len(chords) - 1):
        if len(chords[i + 1]) > 1 and len(chords[i]) > 1:
            y += np.sqrt(np.sum((np.asarray(tonal_centroid(chords[i + 1][1:])) -
                                 np.asarray(tonal_centroid(chords[i][1:]))) ** 2))
        else:
            n -= 1
    CTD = 0 if n == 0 else y / n
    assert len(melody_position) == len(melody_note) == len(melody_duration)
    chord_zip, melody_zip, mdur_zip, bar_zip, _ = _segments(chords, chord_dur, melody_position,
                                                            melody_note, melody_duration)
    DC = 0
    for mm, cm in zip(bar_zip, chord_zip):
        if sum(1 for m in mm if m not in cm) == len(mm):
            DC += 1
    score = count = 0
    for mm, dm, cm in zip(melody_zip, mdur_zip, chord_zip):
        if len(cm) == 1:
            continue
        for k in range(len(mm)):
            if mm[k] != -1:
                s = 0
                for c in cm:
                    d = abs(mm[k] - c)
                    if d in (0, 3, 4, 7, 8, 9):
                        s += 1
                    elif d == 5:
                        s += 0
                    else:
                        s -= 1
                score += s * dm[k]
                count += dm[k]
    PCS = 0 if count == 0 else score / count
    y = count = 0
    for mm, dm, cm in zip(melody_zip, mdur_zip, chord_zip):
        if len(cm) == 1:
            continue
        for k in range(len(mm)):
            if mm[k] != -1:
                y += np.sqrt(np.sum((np.asarray(tonal_centroid([mm[k]])) - np.asarray(tonal_centroid(cm)))) ** 2)
            count += dm[k]
    MCTD = 0 if count == 0 else y / count
    CNR = len(chords) / len(melody_note)
    return {"hist": hist, "CNR": CNR, "CTD": CTD, "DC": DC, "PCS": PCS, "MCTD": MCTD}


def compute_metrics_fixed(chords, chord_dur, melody_position, melody_note, melody_duration):
    """PCS / MCTD with correct per-note durations and an L2 tonal distance."""
    chord_zip, melody_zip, _, _, seg_dur = _segments(chords, chord_dur, melody_position,
                                                     melody_note, melody_duration)
    sc = cnt = ym = cm_ = 0.0
    for mm, dm, cm in zip(melody_zip, seg_dur, chord_zip):
        if len(cm) == 1:
            continue
        cc = np.asarray(tonal_centroid(cm))
        for k in range(len(mm)):
            if mm[k] == -1:
                continue
            s = sum(1 if abs(mm[k] - c) in (0, 3, 4, 7, 8, 9) else (0 if abs(mm[k] - c) == 5 else -1) for c in cm)
            sc += s * dm[k]; cnt += dm[k]
            ym += np.linalg.norm(np.asarray(tonal_centroid([mm[k]])) - cc) * dm[k]; cm_ += dm[k]
    return {"PCS_fixed": sc / cnt if cnt else 0.0, "MCTD_fixed": ym / cm_ if cm_ else 0.0}


def hist_similarity(gt_hists, gen_hists):
    """CHS (official hist_sim)."""
    tot = 0.0
    for gt, com in zip(gt_hists, gen_hists):
        s = 0.0
        for a, b in zip(gt, com):
            s += 1 if (a == 0 and b == 0) else 1 - abs(a - b) / max(a, b)
        tot += s / len(gt)
    return tot / len(gt_hists)


# ------------------------------------------------------------------ helpers
def merge_chord(chords, positions, durations):
    """merge identical consecutive chords within a bar (official)."""
    new_c, new_d = [], []
    assert len(chords) == len(positions) == len(durations)
    i = 0
    while i < len(chords):
        start = i
        while i < len(chords) - 1 and chords[i] == chords[i + 1]:
            i += 1
        i += 1
        end = i
        ss = start
        for j in range(start, end):
            if j < end - 1 and positions[j] >= positions[j + 1]:
                new_c.append(chords[start]); new_d.append(sum(durations[ss:j + 1])); ss = j + 1
            if j == end - 1:
                new_c.append(chords[start]); new_d.append(sum(durations[ss:end]))
    return new_c, new_d


def revise_bar(chord, pitches, position, duration, bar_duration):
    """split notes that cross bar lines (official, single time signature)."""
    chord, pitches, position, duration = list(chord), list(pitches), list(position), list(duration)
    i = 0
    while i < len(duration):
        duration_sum = sum(duration[:i + 1])
        if duration[i] > bar_duration or \
                (duration[i] + duration[i - 1] > bar_duration and (duration_sum - duration[i]) % bar_duration != 0):
            if (duration_sum - duration[i]) % bar_duration == 0:
                tmp = duration[i]
                while tmp >= bar_duration:
                    duration.insert(i, bar_duration); chord.insert(i, chord[i]); pitches.insert(i, pitches[i])
                    tmp -= bar_duration
                    if tmp != 0:
                        position.insert(i + 1, 0)
                    i += 1
                if tmp != 0:
                    duration.insert(i, tmp); chord.insert(i, chord[i]); pitches.insert(i, pitches[i])
                    i += 1
                del duration[i], chord[i], pitches[i]
            else:
                duration_sum -= duration[i]
                fill = bar_duration - duration_sum % bar_duration
                duration.insert(i, fill); pitches.insert(i, pitches[i]); chord.insert(i, chord[i])
                position.insert(i + 1, 0)
                duration[i + 1] -= fill
                i += 1
        i += 1
    return chord, pitches, position, duration


class CopyIndex:
    """Longest chord(+duration) progression copied from the training set, in
    beats (official compute_corpus_level_copy), vectorised over the whole
    training corpus with numpy."""

    def __init__(self, gt_chords, gt_durs):
        self.code = {}
        toks, seg_start, isint = [], [], []
        for cs, ds in zip(gt_chords, gt_durs):
            seg_start.append(len(toks))
            for c, d in zip(cs, ds):
                toks += [self._c(c), self._d(d)]
                isint += [False, True]
            toks.append(-1); isint.append(False)      # separator, never matches
        self.b = np.array(toks, dtype=np.int64)
        self.seg = np.array(seg_start)

    def _c(self, c):
        return self.code.setdefault(("c", tuple(c)), len(self.code))

    def _d(self, d):
        return self.code.setdefault(("d", int(d)), len(self.code))

    def query(self, chords, durs):
        a, aint, adur = [], [], []
        for c, d in zip(chords, durs):
            a += [self.code.get(("c", tuple(c)), -2), self.code.get(("d", int(d)), -3)]
            aint += [False, True]; adur += [0, int(d)]
        a = np.array(a); aint = np.array(aint); pre = np.concatenate([[0], np.cumsum(adur)])
        m = len(self.b)
        nseg = len(self.seg)
        best_len = np.zeros(nseg, dtype=np.int64)
        best_end = np.zeros(nseg, dtype=np.int64)
        prev = np.zeros(m + 1, dtype=np.int32)
        for i in range(1, len(a) + 1):
            eq = self.b == a[i - 1]
            diag = prev[:-1]
            if aint[i - 1]:
                eq &= diag != 0
            cur = np.zeros(m + 1, dtype=np.int32)
            cur[1:] = np.where(eq, diag + 1, 0)
            rowmax = np.maximum.reduceat(cur[1:], self.seg)
            upd = np.nonzero(rowmax > best_len)[0]
            for s in upd:
                best_len[s] = rowmax[s]; best_end[s] = i
            prev = cur
        best = 0
        for s in range(nseg):
            L = best_len[s]
            if L <= 1:
                continue
            i = best_end[s]
            num = pre[i] - pre[i - L]        # trailing chord token adds no duration
            trim = L - (0 if aint[i - 1] else 1)
            if trim >= 2:
                best = max(best, num)
        return best / 24
