"""RL-Chord demo: type a melody, let a trained model choose the chords, listen.

    python demo.py examples/drunken_sailor.txt --play
    python demo.py examples/ode_to_joy.txt --models DQN CLSTM --play
    python demo.py --notes "C4:1 D4:1 E4:1 F4:1 G4:2 G4:2" --play

For every melody it writes to demo_out/<name>/:
    1_melody.wav           the melody alone
    2_model_<MODEL>.wav    melody + chords chosen by the model
    3_original.wav         melody + the reference chords from the file (if given)
    all_in_one.wav         the three one after another (handy for a presentation)
    *.mid                  the same as MIDI files (open in any player / DAW)
    chords.txt             chord names bar by bar, and agreement with the reference

Melody file format (see examples/*.txt):
    title: Drunken Sailor
    tempo: 120            # quarter notes per minute
    time: 4/4
    pickup: 0             # length of an upbeat before bar 1, in quarter notes
    melody:
    A4 1  A4 1/2  A4 1/2 | A4 1  D4 1 ...     note + duration in quarter notes
                                              (1 = quarter, 1/2 = eighth, 2 = half,
                                               1.5 = dotted quarter, 1/3 = triplet eighth)
                                              R = rest, '|' = optional bar line
    chords:               # optional reference harmonisation: symbol + duration
    Dm 8  C 8  Dm 8  C 4  Dm 4
Chord symbols: C Cm C7 Cmaj7 Cm7 Cdim Caug Csus4 Csus2 C6 Cm6 Cdim7 Cm7b5, with # or b,
and an optional slash bass (C/E). N = no chord.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import wave
from fractions import Fraction

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rlchord.models import build                       # noqa: E402
from rlchord.data import load_oh_types                 # noqa: E402
from evaluate import generate, generate_oh             # noqa: E402

TPQ = 24                                               # ticks per quarter note (model resolution)
ALLOWED = [96, 72, 48, 36, 32, 24, 18, 16, 12, 8, 6, 4]  # durations the model knows
NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
QUALITIES = {  # suffix -> intervals above the root
    "": (0, 4, 7), "m": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8), "+": (0, 4, 8),
    "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "M7": (0, 4, 7, 11), "m7": (0, 3, 7, 10),
    "m7b5": (0, 3, 6, 10), "dim7": (0, 3, 6, 9), "sus4": (0, 5, 7), "sus2": (0, 2, 7),
    "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9), "mmaj7": (0, 3, 7, 11), "aug7": (0, 4, 8, 10),
}
NAME_ORDER = ["", "m", "7", "m7", "maj7", "dim", "aug", "sus4", "sus2", "6", "m6", "dim7",
              "m7b5", "mmaj7", "aug7"]


# ------------------------------------------------------------------ parsing
def parse_pitch(tok):
    if tok.upper() in ("R", "REST", "-"):
        return 0
    m = re.fullmatch(r"([A-Ga-g])([#b]?)(-?\d)", tok)
    if not m:
        raise ValueError(f"cannot read note '{tok}' (expected e.g. C4, F#3, Bb4 or R)")
    pc = PC[m.group(1).upper()] + {"#": 1, "b": -1, "": 0}[m.group(2)]
    return 12 * (int(m.group(3)) + 1) + pc


def parse_dur(tok):
    try:
        return Fraction(tok)
    except ValueError:
        raise ValueError(f"cannot read duration '{tok}' (expected e.g. 1, 1/2, 1.5)")


def pairs(text):
    toks = [t for t in text.replace("|", " ").split() if t]
    out, i = [], 0
    while i < len(toks):
        if ":" in toks[i]:
            a, b = toks[i].split(":", 1)
            out.append((a, b)); i += 1
        else:
            if i + 1 >= len(toks):
                raise ValueError(f"'{toks[i]}' has no duration")
            out.append((toks[i], toks[i + 1])); i += 2
    return out


def parse_chord_symbol(sym):
    if sym.upper() in ("N", "NC", "N.C."):
        return None
    m = re.fullmatch(r"([A-G])([#b]?)([^/]*)(?:/([A-G])([#b]?))?", sym)
    if not m or m.group(3) not in QUALITIES:
        raise ValueError(f"cannot read chord '{sym}'")
    acc = {"#": 1, "b": -1, "": 0}
    root = (PC[m.group(1)] + acc[m.group(2)]) % 12
    pcs = [(root + i) % 12 for i in QUALITIES[m.group(3)]]
    bass = (PC[m.group(4)] + acc[m.group(5)]) % 12 if m.group(4) else root
    return {"pcs": pcs, "bass": bass, "name": sym}


def parse_song(text, default_title="melody"):
    meta = {"title": default_title, "tempo": 100, "time": "4/4", "pickup": "0"}
    sections = {"melody": [], "chords": []}
    cur = None
    for line in text.splitlines():
        line = re.sub(r"(^|\s)#.*$", "", line).strip()   # '#' starts a comment, but not in C#4
        if not line:
            continue
        m = re.fullmatch(r"(\w+)\s*:\s*(.*)", line)
        if m and m.group(1).lower() in ("title", "tempo", "time", "pickup", "melody", "chords"):
            key, val = m.group(1).lower(), m.group(2)
            if key in sections:
                cur = key
                if val:
                    sections[key].append(val)
            else:
                meta[key] = val
            continue
        if cur is None:
            cur = "melody"
        sections[cur].append(line)
    num, den = (int(x) for x in meta["time"].split("/"))
    song = {"title": meta["title"], "tempo": float(meta["tempo"]),
            "bar": int(round(4 * TPQ * num / den)), "pickup": int(round(parse_dur(meta["pickup"]) * TPQ)),
            "melody": [(parse_pitch(p), int(round(parse_dur(d) * TPQ))) for p, d in pairs(" ".join(sections["melody"]))],
            "chords": [(parse_chord_symbol(c), int(round(parse_dur(d) * TPQ)))
                       for c, d in pairs(" ".join(sections["chords"]))]}
    if len(song["melody"]) < 8:
        raise ValueError("the melody needs at least 8 notes")
    return song


# ------------------------------------------------------------- model input
def split_duration(d):
    parts = []
    while d > 0:
        for a in ALLOWED:
            if a <= d:
                parts.append(a); d -= a
                break
        else:
            if parts:
                parts[-1] += d    # tiny remainder (< 1/6 quarter): absorb into the last piece
            else:
                parts.append(4)
            d = 0
    return parts


def to_model_input(song, key_shift=0):
    """melody -> pieces with start tick, duration, pitch; plus the model's
    representation (pitch, duration in ticks, position in bar // 2).
    key_shift transposes what the model sees (not what is played)."""
    pitches = [p + key_shift for p, _ in song["melody"] if p]
    shift = key_shift
    while pitches and min(pitches) + shift < 48:
        shift += 12
    while pitches and max(pitches) + shift > 95:
        shift -= 12
    pieces, t = [], 0
    pos = (song["bar"] - song["pickup"]) % song["bar"]
    for p, d in song["melody"]:
        for k, part in enumerate(split_duration(d)):
            mp = min(max(p + shift, 48), 95) if p else 0   # shift includes key_shift
            pieces.append({"start": t, "dur": part, "pitch": p, "model_pitch": mp, "pos": pos,
                           "tied": k > 0})
            t += part
            pos = (pos + part) % song["bar"]
    model_song = {"pitchs": [x["model_pitch"] for x in pieces], "durations": [x["dur"] for x in pieces],
                  "bars": [min(x["pos"] // 2, 71) for x in pieces]}
    return pieces, model_song, shift


# ------------------------------------------------------------------ chords
def order_to_chord(order, back=0):
    """model output [octave_idx, pc1, pc2, ...] (bass first) -> chord dict;
    back = semitones to transpose the chord back down (see --shift)"""
    if len(order) <= 1:
        return None
    pcs = [(p - back) % 12 for p in order[1:]]
    return {"pcs": pcs, "bass": pcs[0], "name": chord_name(pcs)}


def chord_name(pcs):
    bass, s = pcs[0], set(pcs)
    for root in [bass] + [p for p in pcs if p != bass]:
        iv = tuple(sorted((p - root) % 12 for p in s))
        for q in NAME_ORDER:
            if tuple(sorted(QUALITIES[q])) == iv:
                return NOTE_NAMES[root] + q + ("" if root == bass else "/" + NOTE_NAMES[bass])
    return "{" + "-".join(NOTE_NAMES[p] for p in pcs) + "}"


def key(ch):
    return None if ch is None else frozenset(ch["pcs"])


def model_timeline(pieces, orders, bar, pickup, back=0):
    """per-note chords -> sustained chord segments (merged while unchanged,
    re-struck at every bar line)."""
    segs = []
    for pc, order in zip(pieces, orders):
        ch = order_to_chord(order, back)
        at_bar = (pc["start"] + bar - pickup) % bar == 0 if pickup else pc["start"] % bar == 0
        if segs and key(segs[-1]["chord"]) == key(ch) and not at_bar:
            segs[-1]["dur"] += pc["dur"]
        else:
            segs.append({"start": pc["start"], "dur": pc["dur"], "chord": ch})
    return segs


def reference_timeline(song):
    segs, t = [], 0
    for ch, d in song["chords"]:
        segs.append({"start": t, "dur": d, "chord": ch})
        t += d
    return segs


def chord_at(segs, t):
    for s in segs:
        if s["start"] <= t < s["start"] + s["dur"]:
            return s["chord"]
    return None


def agreement(model_segs, ref_segs, total):
    same = root = n = 0
    for t in range(0, total, 2):
        r = chord_at(ref_segs, t)
        if r is None:
            continue
        m = chord_at(model_segs, t)
        n += 1
        if m is not None and key(m) == key(r):
            same += 1
        if m is not None and chord_root(m) == chord_root(r):
            root += 1
    return (same / n, root / n) if n else (None, None)


def chord_root(ch):
    name = ch["name"]
    m = re.match(r"([A-G][#b]?)", name)
    if not m:
        return None
    n = m.group(1)
    return (PC[n[0]] + (1 if n[1:] == "#" else -1 if n[1:] == "b" else 0)) % 12


def bar_listing(segs, total, bar, pickup):
    """'| Dm | Dm C | ...' chord names per bar"""
    out, b0 = [], -pickup if pickup else 0
    while b0 < total:
        names = []
        for s in segs:
            if s["start"] < b0 + bar and s["start"] + s["dur"] > max(b0, 0):
                nm = s["chord"]["name"] if s["chord"] else "N"
                if not names or names[-1] != nm:
                    names.append(nm)
        out.append(" ".join(names) or "-")
        b0 += bar
    return "| " + " | ".join(out) + " |"


# ------------------------------------------------------------------- audio
SR = 22050


def voicing(ch):
    """close voicing around C3-C4 plus a bass note"""
    if ch is None:
        return [], None
    notes, prev = [], 47
    for p in ch["pcs"]:
        n = prev + 1 + ((p - (prev + 1)) % 12)
        notes.append(n); prev = n
    while notes[0] < 52:
        notes = [n + 12 for n in notes]
    while notes[0] > 60:
        notes = [n - 12 for n in notes]
    bass = 36 + (ch["bass"] - 36) % 12
    return notes, bass


def tone(freq, dur_s, kind):
    n = max(int(dur_s * SR), 1)
    t = np.arange(n) / SR
    if kind == "melody":
        w = np.sin(2 * np.pi * freq * t) + .45 * np.sin(4 * np.pi * freq * t) + .2 * np.sin(6 * np.pi * freq * t)
        env = np.minimum(1, t / .01) * (0.65 + 0.35 * np.exp(-t * 6))
    elif kind == "chord":
        w = np.sin(2 * np.pi * freq * t) + .25 * np.sin(4 * np.pi * freq * t) + .08 * np.sin(6 * np.pi * freq * t)
        env = np.minimum(1, t / .02) * (0.35 + 0.65 * np.exp(-t * 1.8))
    else:  # bass
        w = np.sin(2 * np.pi * freq * t) + .35 * np.sin(4 * np.pi * freq * t)
        env = np.minimum(1, t / .01) * np.exp(-t * 2.2)
    rel = min(int(.06 * SR), n)
    env[-rel:] *= np.linspace(1, 0, rel)
    return w * env


def midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def render(song, pieces, chord_segs=None):
    sec = 60.0 / song["tempo"] / TPQ
    total = pieces[-1]["start"] + pieces[-1]["dur"]
    out = np.zeros(int(total * sec * SR) + SR)

    def add(sig, start_tick, gain):
        i = int(start_tick * sec * SR)
        out[i:i + len(sig)] += gain * sig[:len(out) - i]

    # melody: tied pieces are played as one note
    i = 0
    while i < len(pieces):
        p, d = pieces[i], pieces[i]["dur"]
        j = i + 1
        while j < len(pieces) and pieces[j]["tied"]:
            d += pieces[j]["dur"]; j += 1
        if p["pitch"]:
            add(tone(midi_hz(p["pitch"]), d * sec * .95, "melody"), p["start"], .32)
        i = j
    for s in chord_segs or []:
        notes, bass = voicing(s["chord"])
        dur = s["dur"] * sec * .98
        for n in notes:
            add(tone(midi_hz(n), dur, "chord"), s["start"], .13)
        if bass is not None:
            add(tone(midi_hz(bass), dur, "bass"), s["start"], .22)
    peak = np.abs(out).max()
    return out / peak * .9 if peak > 0 else out


def write_wav(path, sig):
    data = (np.clip(sig, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(data.tobytes())


def write_midi(path, song, pieces, chord_segs=None):
    """minimal type-1 MIDI writer (no external libraries)"""
    ppq, scale = 480, 480 // TPQ

    def vlq(n):
        b = [n & 0x7F]
        n >>= 7
        while n:
            b.insert(0, (n & 0x7F) | 0x80); n >>= 7
        return bytes(b)

    def track(events):
        events.sort(key=lambda e: (e[0], e[1]))
        data, last = b"", 0
        for t, order, msg in events:
            data += vlq(t - last) + msg; last = t
        data += vlq(0) + b"\xff\x2f\x00"
        return b"MTrk" + len(data).to_bytes(4, "big") + data

    tempo = int(60_000_000 / song["tempo"])
    tracks = [track([(0, 0, b"\xff\x51\x03" + tempo.to_bytes(3, "big"))])]
    mel, i = [(0, 0, bytes([0xC0, 0]))], 0
    while i < len(pieces):
        p, d = pieces[i], pieces[i]["dur"]
        j = i + 1
        while j < len(pieces) and pieces[j]["tied"]:
            d += pieces[j]["dur"]; j += 1
        if p["pitch"]:
            mel += [(p["start"] * scale, 1, bytes([0x90, p["pitch"], 96])),
                    ((p["start"] + d) * scale, 0, bytes([0x80, p["pitch"], 0]))]
        i = j
    tracks.append(track(mel))
    if chord_segs:
        ch = [(0, 0, bytes([0xC1, 4])), (0, 0, bytes([0xC2, 32]))]
        for s in chord_segs:
            notes, bass = voicing(s["chord"])
            a, b = s["start"] * scale, (s["start"] + s["dur"]) * scale
            for n in notes:
                ch += [(a, 1, bytes([0x91, n, 64])), (b, 0, bytes([0x81, n, 0]))]
            if bass is not None:
                ch += [(a, 1, bytes([0x92, bass, 80])), (b, 0, bytes([0x82, bass, 0]))]
        tracks.append(track(ch))
    with open(path, "wb") as f:
        f.write(b"MThd" + (6).to_bytes(4, "big") + (1).to_bytes(2, "big") +
                len(tracks).to_bytes(2, "big") + ppq.to_bytes(2, "big") + b"".join(tracks))


def play(path):
    print(f"   playing {os.path.basename(path)} ...", flush=True)
    if os.name == "nt":
        import winsound
        winsound.PlaySound(path, winsound.SND_FILENAME)
        return
    for cmd in (["afplay"], ["paplay"], ["aplay", "-q"], ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]):
        if shutil.which(cmd[0]):
            subprocess.call(cmd + [path])
            return
    print("   (no audio player found - open the file yourself)")


# -------------------------------------------------------------------- main
def load_model(name, ckpt_dir, data_dir, dataset="NMD", ckpt_name="best.pth"):
    oh_types = load_oh_types(data_dir, dataset) if name.endswith("_OH") else None
    arch = name if "_OH" in name else name.split("_")[0]
    if "_OH" in name:
        arch = name[:name.index("_OH") + 3]
    model = build(arch, 512, len(oh_types or [0]))
    path = os.path.join(ckpt_dir, f"{dataset}-{name}-64", ckpt_name)
    if not os.path.exists(path):
        raise SystemExit(f"checkpoint not found: {path}  (train it first, or pass --ckpt_dir)")
    sd = torch.load(path, map_location="cpu")
    model.load_state_dict(sd.get("model", sd))
    model.eval()
    return model, arch, oh_types


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", help="melody file (see examples/)")
    ap.add_argument("--notes", help='melody inline, e.g. "C4:1 D4:1/2 E4:1/2 R:1 ..."')
    ap.add_argument("--chords", help='reference chords inline, e.g. "C:4 G:4 C:4"')
    ap.add_argument("--tempo", type=float, help="override tempo (quarter notes per minute)")
    ap.add_argument("--time", help="override time signature, e.g. 3/4")
    ap.add_argument("--models", nargs="+", default=["DQN"], help="DQN CLSTM PG CLSTM_OH BLSTM_OH ...")
    ap.add_argument("--ckpt_dir", default="ckpt")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="demo_out")
    ap.add_argument("--play", action="store_true", help="play melody -> model -> original")
    ap.add_argument("--skip_melody", action="store_true",
                    help="leave out the melody-only version (play/compare only the models and the original)")
    ap.add_argument("--shift", type=int, default=0,
                    help="let the model harmonise the melody transposed by N semitones, then transpose "
                         "its chords back (playback stays in the original key). The model is noticeably "
                         "key-dependent, so trying a few values (-5..6) can give a better result.")
    a = ap.parse_args()
    os.chdir(HERE)

    if a.file:
        text = open(a.file, encoding="utf-8").read()
        name = os.path.splitext(os.path.basename(a.file))[0]
    elif a.notes:
        text = "melody:\n" + a.notes + ("\nchords:\n" + a.chords if a.chords else "")
        name = "inline"
    else:
        ap.error("give a melody file or --notes")
    if a.tempo:
        text += f"\ntempo: {a.tempo}"
    if a.time:
        text += f"\ntime: {a.time}"
    song = parse_song(text, name)
    pieces, mod_song, shift = to_model_input(song, a.shift)
    octave_shift = shift - a.shift
    total = pieces[-1]["start"] + pieces[-1]["dur"]
    out_dir = os.path.join(a.out, name)
    os.makedirs(out_dir, exist_ok=True)
    report = [f"{song['title']}  ({len(song['melody'])} notes, {song['tempo']:g} bpm, "
              f"bar = {song['bar'] / TPQ:g} quarters)"]
    if a.shift:
        report.append(f"(model harmonised the melody {a.shift:+d} semitones away; chords transposed back)")
    if octave_shift:
        report.append(f"(melody moved {octave_shift:+d} semitones into the model's range; playback is unchanged)")

    files = []
    if not a.skip_melody:
        p = os.path.join(out_dir, "1_melody.wav")
        write_wav(p, render(song, pieces)); write_midi(p[:-4] + ".mid", song, pieces)
        files.append(("melody only", p))

    ref = reference_timeline(song) if song["chords"] else None
    for m in a.models:
        model, arch, oh_types = load_model(m, a.ckpt_dir, a.data_dir)
        with torch.no_grad():
            orders = generate_oh(model, arch, mod_song, oh_types) if arch.endswith("_OH") \
                else generate(model, arch, mod_song)
        segs = model_timeline(pieces, orders, song["bar"], song["pickup"], a.shift)
        tag = m + (f"_shift{a.shift:+d}" if a.shift else "")
        p = os.path.join(out_dir, f"2_model_{tag}.wav")
        write_wav(p, render(song, pieces, segs)); write_midi(p[:-4] + ".mid", song, pieces, segs)
        files.append((f"melody + {tag} chords", p))
        report.append(f"\n{tag}:\n  " + bar_listing(segs, total, song["bar"], song["pickup"]))
        if ref:
            same, root = agreement(segs, ref, total)
            report.append(f"  agreement with the reference: same chord {same:.0%} of the time, "
                          f"same root {root:.0%}")

    if ref:
        p = os.path.join(out_dir, "3_original.wav")
        write_wav(p, render(song, pieces, ref)); write_midi(p[:-4] + ".mid", song, pieces, ref)
        files.append(("melody + reference chords", p))
        report.append("\nreference:\n  " + bar_listing(ref, total, song["bar"], song["pickup"]))

    # everything in one file with 1.5 s of silence in between
    gap = np.zeros(int(1.5 * SR))
    parts = []
    for _, f in files:
        with wave.open(f, "rb") as w:
            parts += [np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float) / 32767, gap]
    write_wav(os.path.join(out_dir, "all_in_one.wav"), np.concatenate(parts))

    text_report = "\n".join(report)
    open(os.path.join(out_dir, "chords.txt"), "w", encoding="utf-8").write(text_report + "\n")
    print(text_report)
    print(f"\nfiles in {out_dir}/ :")
    for label, f in files:
        print(f"  {os.path.basename(f):24s} {label}")
    print("  all_in_one.wav           all of the above in a row (+ .mid files)")
    if a.play:
        for label, f in files:
            print(f"\n>> {label}")
            play(f)


if __name__ == "__main__":
    main()