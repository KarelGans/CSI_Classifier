"""Steady-level comparison of runs (less noisy than the best single epoch).

For every run with probs.npz: mean test macro-F1 of the EMA weights over epochs 10..end, the same
split by device (56 / 232 columns), mean test running F1, and the best single test F1.
Usage: python code/steady.py [substring filter]
"""
import os, sys, glob, json, numpy as np
from sklearn.metrics import f1_score

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
te = np.load(os.path.join(WS, "data", "cache", "test.npz"), allow_pickle=True)
y, dev = te["label"], te["ncols"]
flt = sys.argv[1] if len(sys.argv) > 1 else ""
rows = []
for d in sorted(glob.glob(os.path.join(WS, "runs", "*", "*"))):
    pz = os.path.join(d, "probs.npz")
    if flt not in d or not os.path.exists(pz):
        continue
    P = np.load(pz)
    for kind in ("ema", "swa"):
        k = f"test_{kind}"
        if k not in P:
            continue
        A = P[k].astype(np.float32)
        ok = [e for e in range(9, len(A)) if not np.isnan(A[e]).any()]
        if not ok:
            continue
        f = [f1_score(y, A[e].argmax(1), average="macro") for e in ok]
        f56 = [f1_score(y[dev == 56], A[e][dev == 56].argmax(1), average="macro") for e in ok]
        f232 = [f1_score(y[dev == 232], A[e][dev == 232].argmax(1), average="macro") for e in ok]
        run = [f1_score(y, A[e].argmax(1), average=None, labels=range(5))[1] for e in ok]
        best = max(f1_score(y, P[kk][e].astype(np.float32).argmax(1), average="macro")
                   for kk in P.files if kk.startswith("test_") for e in range(len(P[kk]))
                   if not np.isnan(P[kk][e].astype(np.float32)).any())
        rows.append((os.path.relpath(d, os.path.join(WS, "runs")) + ("" if kind == "ema" else " [SWA]"),
                     np.mean(f), np.mean(f56), np.mean(f232), np.mean(run), best, len(A)))
rows.sort(key=lambda r: -r[1])
print(f"{'run':38s} {'steady':>7s} {'dev56':>7s} {'dev232':>7s} {'run F1':>7s} {'best':>7s} ep")
for r in rows:
    print(f"{r[0]:38s} {r[1]:7.4f} {r[2]:7.4f} {r[3]:7.4f} {r[4]:7.4f} {r[5]:7.4f} {r[6]}")
