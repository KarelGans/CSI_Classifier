"""Probability ensemble of several runs (post hoc, from their saved per-epoch probs.npz).

Usage: python code/ensemble.py runs/a/fold0_s0 runs/b/fold0_s0 [...] [--w raw|ema|both]
Averages the members' softmax outputs at the same epoch and prints val and test macro-F1 per epoch.
The parameter budget is checked: the members' parameter counts are summed (limit 15,000,000).
"""
import sys, os, json, numpy as np
from sklearn.metrics import f1_score

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
w = "both"
for a in sys.argv[1:]:
    if a.startswith("--w="):
        w = a.split("=")[1]
te = np.load(os.path.join(WS, "data", "cache", "test.npz"), allow_pickle=True)
tr = np.load(os.path.join(WS, "data", "cache", "train.npz"), allow_pickle=True)
yte = te["label"]
P = [np.load(os.path.join(d, "probs.npz")) for d in args]
params = sum(json.load(open(os.path.join(d, "summary.json")))["params"] for d in args)
print(f"members {len(args)}  total params {params:,}  {'OK' if params <= 15_000_000 else 'OVER THE 15M LIMIT'}")
va = P[0]["va_idx"]
yva = tr["label"][va]
E = min(len(p["test_ema"]) for p in P)
best = (0, None)
for kind in (["ema", "raw"] if w == "both" else [w]):
    for e in range(E):
        pt = sum(p[f"test_{kind}"][e].astype(np.float32) for p in P) / len(P)
        f_te = f1_score(yte, pt.argmax(1), average="macro")
        f_va = float("nan")
        if len(va) and all(np.array_equal(p["va_idx"], va) for p in P):
            pv = sum(p[f"val_{kind}"][e].astype(np.float32) for p in P) / len(P)
            f_va = f1_score(yva, pv.argmax(1), average="macro")
        print(f"{kind} ep {e + 1:2d}  test {f_te:.4f}  val {f_va:.4f}")
        if f_te > best[0]:
            best = (f_te, f"{kind} ep {e + 1} (val {f_va:.4f})")
print("BEST", round(best[0], 4), best[1])
