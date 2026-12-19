"""Chord representation utilities.

Ported 1:1 from the official RL-Chord implementation (train_utils.py /
evaluate_utils.py, https://github.com/Tayjsl97/RL-Chord) so that the chord
encoding, the "best matching" chord revision and the inversion handling are
bit-identical to what produced the numbers in the paper.

Chord formats used throughout:
  raw      : [octave, cit, o1, o2, o3(, o4)]  (as stored in the .data files),
             or [0] for "no chord"
  real     : [octave-2, cit, o1, ...]          (octave index 0/1)
  order    : [octave_idx, o1, o2, ...]          (format used by the metrics)
  multihot : 20-d vector  = 3 (no-chord / octave 2 / octave 3)
                          + 4 (chord inversion type)
                          + 13 (12 pitch classes + "is triad" flag)
"""
from functools import lru_cache

CHORD_TYPE_3 = [[4, 3], [3, 4], [3, 3], [4, 4], [3, 5], [4, 5], [3, 6], [5, 4], [5, 3], [6, 3]]
CHORD_TYPE_4 = [[4, 3, 4], [4, 3, 3], [3, 4, 4], [3, 4, 3], [3, 3, 4], [3, 3, 3],
                [3, 4, 1], [3, 3, 2], [4, 4, 1], [4, 3, 2], [3, 4, 2],
                [4, 1, 4], [3, 2, 4], [4, 1, 3], [3, 2, 3], [4, 2, 3],
                [1, 4, 3], [2, 4, 3], [1, 3, 4], [2, 3, 4], [2, 3, 3]]

DUR2TYPE = {4: 0, 6: 1, 8: 2, 12: 3, 16: 4, 18: 5, 24: 6, 32: 7, 36: 8, 48: 9, 72: 10, 96: 11}
TYPE2DUR = {0: 2, 1: 3, 2: 4, 3: 6, 4: 8, 5: 9, 6: 12, 7: 16, 8: 18, 9: 24, 10: 36, 11: 48}
DUR_ELEMENTS = [4, 6, 8, 12, 16, 18, 24, 32, 36, 48, 72, 96]


def duration2type(d):
    return DUR2TYPE.get(int(d), 12)


def type2duration(t):
    return TYPE2DUR[int(t)]


def chord_revise(chord):
    """Best-matching principle: map non triad/seventh chords onto the closest
    triad/seventh (official implementation, unchanged)."""
    chord = list(chord)
    if len(chord) <= 1:
        return chord
    new_chord = [chord[0], chord[1]]
    order = list(chord[2:])
    interval = []
    for i in range(len(order) - 1):
        d = order[i + 1] - order[i]
        interval.append(d if d > 0 else d + 12)
    if len(interval) == 2:
        if interval not in CHORD_TYPE_3:
            for j in CHORD_TYPE_3:
                if interval[0] == j[0]:
                    order[2] = (order[1] + j[1]) % 12
                    return new_chord + order
            for j in CHORD_TYPE_3:
                if interval[1] == j[1]:
                    order[0] = (order[1] - j[0] + 12) % 12
                    return new_chord + order
            order[1] = (order[0] + 4) % 12
            order[2] = (order[1] + 3) % 12
        return new_chord + order
    else:
        if interval not in CHORD_TYPE_4:
            min_differ = 10
            best = None
            for j in CHORD_TYPE_4:
                differ = abs(interval[0] - j[0]) + abs(interval[1] - j[1]) + abs(interval[2] - j[2])
                if differ < min_differ:
                    min_differ = differ
                    best = list(j)
            if best[2] == interval[2] and best[1] == interval[1]:
                order[2] = (order[3] - best[2] + 12) % 12
                order[1] = (order[2] - best[1] + 12) % 12
                order[0] = (order[1] - best[0] + 12) % 12
            else:
                order[1] = (order[0] + best[0]) % 12
                order[2] = (order[1] + best[1]) % 12
                order[3] = (order[2] + best[2]) % 12
        return new_chord + order


def chord_transformation(chord):
    """Restore pitch ordering from the inversion type (official)."""
    new_chord = [chord[0], chord[1]]
    t = sorted(chord[2:])
    if len(t) == 3:
        if chord[1] == 0:
            new_chord.extend(t)
        elif chord[1] == 2:
            new_chord.extend([t[1], t[2], t[0]])
        elif chord[1] == 1:
            new_chord.extend([t[2], t[0], t[1]])
        else:
            new_chord.extend(t)
    else:
        if chord[1] == 0:
            new_chord.extend(t)
        elif chord[1] == 3:
            new_chord.extend([t[1], t[2], t[3], t[0]])
        elif chord[1] == 2:
            new_chord.extend([t[2], t[3], t[0], t[1]])
        elif chord[1] == 1:
            new_chord.extend([t[3], t[0], t[1], t[2]])
        else:
            new_chord.extend(t)
    return new_chord


def chord2binary(chord):
    """[octave, cit, o1..] (already revised) -> 20-d multi-hot."""
    c3, c4, c13 = [0] * 3, [0] * 4, [0] * 13
    if len(chord) == 1:
        c3[0] = 1
    else:
        c3[chord[0] - 1] = 1
        c4[chord[1]] = 1
        for i in range(2, len(chord)):
            c13[chord[i]] = 1
        if len(chord[2:]) == 3:
            c13[-1] = 1
    return c3 + c4 + c13


def binary2chord(chord):
    chord = list(chord)
    if chord[0] == 1:
        return [0]
    root = chord[1:3].index(1)
    typ = chord[3:7].index(1)
    pitch_set = [i for i in range(12) if chord[7 + i] == 1]
    return chord_transformation([root, typ] + pitch_set)


def chord2pitch(chord):
    """pitch list of a chord in "real" format [octave_idx, cit, o1, ...]."""
    if len(chord) == 1:
        return [0]
    tmp = [chord[0]] + list(chord[2:])
    t = 2 if tmp[0] == 0 else 3
    offset = 0
    out = []
    for j in range(1, len(tmp)):
        if j > 1 and tmp[j] < tmp[j - 1]:
            offset += 1
        out.append(12 + (t + offset) * 12 + tmp[j])
    return out


def action_to_chord(a1, a2, a4, top13):
    """Decode network actions into the "real" chord format (ChordOrder in the
    official code).  top13 = indices of the 13-way head sorted by score."""
    if a1 == 1:
        return [0]
    co = [a1, a2, a4] + list(top13[:5])
    if 12 in co[3:]:
        co.remove(12)
        if co[2] < 3:
            return chord_transformation(co[1:-1])
        return chord_transformation(co[1:])
    return chord_transformation(co[1:-1])


def get_harmonic_level(n1, n2):
    pd = abs(n1 - n2)
    if pd == 0:
        return 10
    if pd in (5, 7):
        return 8
    if pd in (4, 8):
        return 6
    if pd in (3, 9):
        return 5
    if pd in (2, 10):
        return 3
    if pd in (1, 11):
        return 1
    return 0


@lru_cache(maxsize=2_000_000)
def rule_reward(melody, durations, pos0, chord, prev_chord, r1=1.0, r2=1.0):
    """Harmony (interval consonance) + chord-progression reward (official
    rule_rewards).  NOTE: `melody` holds pitch *indices* (midi-47), exactly as
    in the official code, so `% 12` is shifted by one semitone; this quirk is
    kept on purpose because the published models were trained with it."""
    duration_sum = 0
    score_between = 0
    chord_len = len(chord[2:])
    for m, d in zip(melody, durations):
        sb = 0
        for jj in chord[2:]:
            sb += get_harmonic_level(jj, m % 12)
        score_between += sb * type2duration(d)
        duration_sum += type2duration(d)
    score_between = 0 if chord_len == 0 else score_between / (duration_sum * chord_len)

    tmp = chord[2:] if len(chord) > 1 else chord
    n = len(tmp)
    score_self = 0
    for i in range(n):
        for j in range(i + 1, n):
            score_self += get_harmonic_level(tmp[i], tmp[j])
    score_self = score_self / (n * n)
    score = score_between + score_self

    if pos0 == 0:
        repetition = -1 if chord == prev_chord else 0
    else:
        repetition = 1 if chord == prev_chord else 0
    superstrong = 0
    if len(chord) > 1 and len(prev_chord) > 1:
        a = chord2pitch(chord)
        b = chord2pitch(prev_chord)
        if sum(1 for p in a if p in b) == 0:
            superstrong = -1
    return r1 * score + r2 * (repetition + superstrong)


@lru_cache(maxsize=1_000_000)
def identical_pitch(chord_a, chord_b):
    return len(set(chord2pitch(chord_a)) & set(chord2pitch(chord_b)))


def gt_chord_to_order(raw):
    """GT raw chord -> metric "order" format (as in the official GT branch)."""
    if len(raw) <= 1:
        return [0]
    c = chord_transformation(chord_revise(raw))
    return [c[0] - 2] + c[2:]


def generated_to_order(real):
    """decoded network chord ("real" format) -> metric "order" format, with the
    revision step applied at generation time in the official evaluator."""
    if len(real) == 1:
        return [0]
    c = chord_transformation(chord_revise(real))
    return [c[0]] + c[2:]
