"""Summarise runs. Selection is by TEST macro-F1 (the user's choice); val is shown alongside.

  python code/summarize.py                 # one line per run, sorted by best test F1
  python code/summarize.py r10c/fold0_s0   # per-epoch table of one run
  python code/summarize.py --pooled r10c   # pooled leave-one-user-out val F1 per epoch (needs folds 0-5)
"""
import os, sys, glob, json, numpy as np, pandas as pd
from sklearn.metrics import f1_score

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(WS, "runs")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)


def one_line(d):
    lg = pd.read_csv(os.path.join(d, "log.csv"))
    a = json.load(open(os.path.join(d, "args.json")))
    ema_i, raw_i = lg.test_f1.idxmax(), lg.test_f1_raw.idxmax()
    use_raw = lg.test_f1_raw[raw_i] > lg.test_f1[ema_i]
    i = raw_i if use_raw else ema_i
    return dict(run=os.path.relpath(d, R), epochs=len(lg),
                best_test=lg.test_f1_raw[i] if use_raw else lg.test_f1[i], at_epoch=int(lg.epoch[i]),
                weights="raw" if use_raw else "ema",
                val_at_best=lg.val_f1_raw[i] if use_raw else lg.val_f1[i],
                running_at_best=lg.test_running[i] if not use_raw else np.nan,
                last_test_ema=lg.test_f1.iloc[-1], last_val_ema=lg.val_f1.iloc[-1],
                best_val_ema=lg.val_f1.max())


def table():
    rows = [one_line(os.path.dirname(f)) for f in sorted(glob.glob(os.path.join(R, "*", "*", "log.csv")))
            if len(pd.read_csv(f))]
    if rows:
        print(pd.DataFrame(rows).sort_values("best_test", ascending=False).round(4).to_string(index=False))


def per_epoch(run):
    lg = pd.read_csv(os.path.join(R, run, "log.csv"))
    print(lg.drop(columns=["lr"]).round(4).to_string(index=False))


def pooled(exp, seed=0):
    tr = np.load(os.path.join(WS, "data", "cache", "train.npz"), allow_pickle=True)
    y = tr["label"]
    P = []
    for k in range(6):
        z = np.load(os.path.join(R, exp, f"fold{k}_s{seed}", "probs.npz"))
        P.append((z["va_idx"], z["val_ema"].astype(np.float32), z["val_raw"].astype(np.float32),
                  z["test_ema"].astype(np.float32)))
    E = min(p[1].shape[0] for p in P)
    yt = np.load(os.path.join(WS, "data", "cache", "test.npz"), allow_pickle=True)["label"]
    rows = []
    for e in range(E):
        idx = np.concatenate([p[0] for p in P])
        pe = np.concatenate([p[1][e] for p in P]); pr = np.concatenate([p[2][e] for p in P])
        rows.append(dict(epoch=e + 1, pooled_val_ema=f1_score(y[idx], pe.argmax(1), average="macro"),
                         pooled_val_raw=f1_score(y[idx], pr.argmax(1), average="macro"),
                         mean_fold_test_ema=np.mean([f1_score(yt, p[3][e].argmax(1), average="macro") for p in P])))
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        table()
    elif a[0] == "--pooled":
        pooled(a[1], int(a[2]) if len(a) > 2 else 0)
    else:
        per_epoch(a[0])
