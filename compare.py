"""Side-by-side comparison of reproduced metrics with the paper (NMD).

  python compare.py results_v2/NMD_results.json [results_v2/NMD_ablation_results.json]
Paper numbers: Tables V, VII and IX of Ji et al., TNNLS 2024 (NMD rows).
"""
import json
import sys

METRICS = ["CHS", "CNR", "CTD", "DC", "PCS", "MCTD"]
PAPER = {
    # Table VII
    "GT":        [1.0000, 0.3449, 0.9296, 3.882, 1.8516, 0.0394],
    "BLSTM_OH":  [0.8214, 0.4115, 0.5646, 13.328, 0.3336, 0.0510],
    "CLSTM":     [0.7884, 0.3718, 0.6645, 7.686, 1.6282, 0.0424],
    "PG":        [0.8002, 0.3641, 0.6452, 8.384, 1.6368, 0.0416],
    "DQN":       [0.8337, 0.3546, 0.6900, 5.320, 1.8127, 0.0405],
    "AC":        [0.8108, 0.3708, 0.6439, 5.316, 1.7400, 0.0403],
    # Table V / VI
    "CLSTM_OH":  [0.8353, 0.3131, 0.5959, 15.696, 0.1605, 0.0600],
    # Table IX
    "DQN_noRGT": [0.8377, 0.3678, 0.8019, 5.718, 1.7926, 0.0400],
    "DQN_noRH":  [0.8462, 0.3527, 0.7371, 6.416, 1.7110, 0.0411],
    "DQN_noRCP": [0.8331, 0.3617, 0.7533, 5.722, 1.7266, 0.0408],
}
COPY_PAPER = {"GT": 9.72, "BLSTM_OH": 6.82, "CLSTM": 9.95, "DQN": 9.79}   # Fig. 6(a)


def main():
    res = {}
    for p in sys.argv[1:]:
        res.update(json.load(open(p)))
    head = "| model | " + " | ".join(f"{m} paper / ours" for m in METRICS) + " | copy paper / ours |"
    lines = [head, "|" + "---|" * (len(METRICS) + 2)]
    for k, ref in PAPER.items():
        if k not in res:
            continue
        r = res[k]
        cells = []
        for m, v in zip(METRICS, ref):
            fmt = "{:.2f}" if m == "DC" else "{:.4f}"
            cells.append(f"{fmt.format(v)} / {fmt.format(r[m])}")
        cp = f"{COPY_PAPER[k]:.2f} / {r['copy_beats']:.2f}" if k in COPY_PAPER and "copy_beats" in r else "-"
        lines.append(f"| {k} | " + " | ".join(cells) + f" | {cp} |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
