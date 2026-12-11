"""Build LEADERBOARD.md from runs/*/*/ (finished and in-progress runs).

Ranking = best TEST macro-F1 over all epochs, EMA or raw weights (the user's selection rule).
Val F1 (leave-one-user-out held-out user) is shown at the same epoch, for reference only.
"""
import os, glob, json, datetime, numpy as np, pandas as pd
from sklearn.metrics import f1_score

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(WS, "runs")
CLS = ["jumping", "running", "seated", "walking", "waving"]
BASE = dict(backbone="convnext_nano.in12k_ft_in1k", epochs=30, bs=64, lr=4e-4, bb_mult=0.25, wd=0.05,
            warmup=2.0, ls=0.05, cw_pow=0.5, drop=0.3, drop_path=0.1, ema=0.998, norm="dynamic_window",
            width=128, lc=0.5, xpmix_p=0.5, aug=1.0, mix_p=0.5, tta="4", lp_fixed=0, aug_lp=0,
            lp_min=3.0, lp_max=30.0, aug_eq=0, stretch=1.25, preemph=0, oversample="", noise_max=0.1, dann=0, cm="none", pca_k=0, aug_resid=0, supcon=0, swa_start=0, init_seed=100, aug_env=0, hp_fixed=0, norm_band=0, drop_ud="", kd="", subset="", aug_tilt=0)
NICE = {"lp_fixed": lambda v: f"low-pass {v:g} Hz on all windows (train+test preprocessing)",
        "aug_lp": lambda v: f"random low-pass aug p={v:g}",
        "aug_eq": lambda v: f"random spectral-EQ aug p={v:g}",
        "cw_pow": lambda v: f"class weights freq^-{v:g}",
        "xpmix_p": lambda v: f"cross-user blend p={v:g}",
        "lc": lambda v: f"link consistency {v:g}",
        "norm": lambda v: f"norm={v}",
        "stretch": lambda v: "no time-stretch aug" if v == 1 else f"time-stretch range 1/{v:g}..{v:g}",
        "preemph": lambda v: f"pre-emphasis a={v:g} on all windows (train+test preprocessing)",
        "oversample": lambda v: f"oversample users {v}",
        "noise_max": lambda v: f"gaussian-noise aug sigma up to {v:g}",
        "dann": lambda v: f"user-adversarial (DANN) weight {v:g}",
        "bb_mult": lambda v: f"backbone lr x{v:g}",
        "cm": lambda v: {"pc1_232": "remove 1st principal comp. (common-mode) on 232-col windows",
                         "pc1_all": "remove 1st principal comp. on all windows"}.get(v, v),
        "pca_k": lambda v: f"PCA denoise: keep top-{v} comps (train+test preprocessing)",
        "aug_resid": lambda v: f"noise-floor aug p={v:g}",
        "backbone": lambda v: f"backbone {v}",
        "epochs": lambda v: f"{v} epochs",
        "supcon": lambda v: f"cross-user contrastive loss {v:g}",
        "swa_start": lambda v: f"SWA from epoch {v}",
        "init_seed": lambda v: f"init seed {v}",
        "aug_env": lambda v: f"spectral-envelope transplant aug p={v:g}",
        "hp_fixed": lambda v: f"high-pass {v:g} Hz on all windows (train+test preprocessing)",
        "norm_band": lambda v: f"normalise by RMS above {v:g} Hz",
        "drop_ud": lambda v: f"training data without {v} (user:device[:class])",
        "subset": lambda v: f"SPECIALIST on classes {v} re-splitting r10c's run/walk mass (2 models: over 15M, exploratory)",
        "aug_tilt": lambda v: f"gentle smoothing aug p={v:g} (test-like smoothness)",
        "kd": lambda v: "distilled from " + " + ".join(x.split("/")[1] for x in v.split(","))}

te = np.load(os.path.join(WS, "data", "cache", "test.npz"), allow_pickle=True)
yte, dev = te["label"], te["ncols"]


def describe(a):
    ch = [NICE.get(k, lambda v, k=k: f"{k}={v}")(a[k]) for k in BASE if k in a and a[k] != BASE[k]
          and not (k in ("lp_min", "lp_max") and not a.get("aug_lp"))]
    return "; ".join(ch) if ch else "R10C baseline (Karel recipe)"


def run_info(d):
    lg = pd.read_csv(os.path.join(d, "log.csv"))
    if not len(lg):
        return None
    a = json.load(open(os.path.join(d, "args.json")))
    done = os.path.exists(os.path.join(d, "summary.json"))
    stopped = os.path.exists(os.path.join(d, "STOPPED"))
    cand = [("EMA", "test_f1", "val_f1", "test_ema"), ("raw", "test_f1_raw", "val_f1_raw", "test_raw")]
    if "test_f1_swa" in lg and lg.test_f1_swa.notna().any():
        cand.append(("SWA", "test_f1_swa", "val_f1_swa", "test_swa"))
    w, tc, vc, pk = max(cand, key=lambda c: lg[c[1]].max())
    i = lg[tc].idxmax()
    info = dict(exp=a["exp"], fold=a["fold"], seed=a["seed"], change=describe(a), done=done,
                epochs=f"{len(lg)}/{a['epochs']}", best=lg[tc][i], ep=int(lg.epoch[i]), w=w, val=lg[vc][i],
                last=lg.test_f1.iloc[-1], last_val=lg.val_f1.iloc[-1], log=lg, pc=None, dev56=None, dev232=None,
                stopped=stopped)
    pz = os.path.join(d, "probs.npz")
    if done and os.path.exists(pz):           # exact per-class / per-device numbers for the chosen weights
        P = np.load(pz)[pk][info["ep"] - 1].astype(np.float32).argmax(1)
        info["pc"] = f1_score(yte, P, average=None, labels=range(5))
        info["dev56"] = f1_score(yte[dev == 56], P[dev == 56], average="macro")
        info["dev232"] = f1_score(yte[dev == 232], P[dev == 232], average="macro")
    elif w == "EMA":
        info["pc"] = lg.loc[i, [f"test_{c}" for c in CLS]].values.astype(float)
    return info


def fmt(v, nd=3):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def main():
    runs = [r for r in (run_info(os.path.dirname(f)) for f in glob.glob(os.path.join(R, "*", "*", "log.csv"))) if r]
    runs.sort(key=lambda r: -r["best"])
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    out = [f"# Leaderboard: WiFi CSI activity recognition", "",
           f"_Auto-generated by `code/leaderboard.py`. Last update: {now}._", "",
           "- **Test** = `data/test` with labels from `data/val.csv` (2,619 windows, new people in new rooms). "
           "It is the selection metric: runs are ranked by their **best test macro-F1 over all epochs** "
           "(EMA or raw weights, whichever is higher). Test data is never trained on.",
           "- **Val** = the user held out by leave-one-user-out (Karel's split; fold 0 = u1). "
           "Shown at the same epoch, for reference only. `full` = trained on all 6 users, so it has no val.",
           "- Every model has at most 15,000,000 parameters (ConvNeXt-Nano = 14,953,205) and uses 4 test-time views.",
           "- Target: test macro-F1 >= 0.80.", "",
           "## Ranking", "",
           "Each epoch is scored with two versions of the model: **raw** = weights at the end of the epoch, "
           "**EMA** = smoothed running average of recent weights, **SWA** (some runs) = plain average of all weights since a given epoch.", "",
           "- **TEST F1** = highest test macro-F1 of the run (any epoch, raw, EMA or SWA).",
           "- **VAL F1** = val macro-F1 of *that same model* (same epoch, same weights). It is not the best val score.",
           "- **best VAL F1** = highest val macro-F1 of the run (any epoch, any weights), so it is always >= VAL F1.", "",
           "| # | experiment | change vs baseline | trained on | status | **TEST F1** | **VAL F1** (same model) | epoch (weights) "
           "| best VAL F1 (epoch, weights) | last epoch TEST / VAL (EMA) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in enumerate(runs, 1):
        users = "all 6 users" if r["fold"] == "full" else f"5 users (u{int(r['fold']) + 1} held out)"
        status = "done" if r["done"] else (f"stopped at {r['epochs']}" if r.get("stopped") else f"running {r['epochs']}")
        lg = r["log"]
        vcols = [("EMA", "val_f1"), ("raw", "val_f1_raw")] + ([("SWA", "val_f1_swa")] if "val_f1_swa" in lg else [])
        vcols = [c for c in vcols if lg[c[1]].notna().any()]
        if vcols:
            wv, vc_ = max(vcols, key=lambda c: lg[c[1]].max())
            jv = lg[vc_].idxmax()
            bv = f"{lg[vc_][jv]:.4f} (ep {int(lg.epoch[jv])}, {wv})"
        else:
            bv = "n/a (no held-out user)"
        val = fmt(r["val"], 4) if not np.isnan(r["val"]) else "n/a"
        out.append(f"| {k} | `{r['exp']}` seed {r['seed']} | {r['change']} | {users} | {status} | **{fmt(r['best'], 4)}** | **{val}** "
                   f"| {r['ep']} ({r['w']}) | {bv} | {fmt(r['last'], 4)} / {fmt(r['last_val'], 4)} |")
    out += ["", "## Test F1 per class and per device (at each run's best-test epoch)", "",
            "| # | experiment | jumping | **running** | seated | walking | waving | 56-col device | 232-col device |",
            "|---|---|---|---|---|---|---|---|---|"]
    for k, r in enumerate(runs, 1):
        pc = [fmt(v, 3) for v in r["pc"]] if r["pc"] is not None else ["—"] * 5
        pc[1] = f"**{pc[1]}**"
        out.append(f"| {k} | `{r['exp']}` seed {r['seed']} | " + " | ".join(pc) + f" | {fmt(r['dev56'])} | {fmt(r['dev232'])} |")
    out += ["", "Per-class and per-device numbers are exact for finished runs. For a run in progress whose "
            "best epoch used raw weights they show `—` until it finishes.", "",
            "## Per-epoch TEST and VAL macro-F1", ""]
    for r in runs:
        lg = r["log"]
        out += [f"### `{r['exp']}` seed {r['seed']} ({'all users' if r['fold'] == 'full' else 'fold ' + r['fold']}): "
                f"{r['change']}, best test {fmt(r['best'], 4)}", "",
                "| epoch | **TEST F1 (EMA)** | **VAL F1 (EMA)** | TEST F1 (raw) | VAL F1 (raw) | test running F1 (EMA) |",
                "|---|---|---|---|---|---|"]
        for _, row in lg.iterrows():
            out.append(f"| {int(row.epoch)} | {fmt(row.test_f1, 4)} | {fmt(row.val_f1, 4)} | {fmt(row.test_f1_raw, 4)} "
                       f"| {fmt(row.val_f1_raw, 4)} | {fmt(row.test_running, 3)} |")
        out += [""]
    q = os.path.join(WS, "jobs", "par.txt")
    pending = [l.strip() for l in open(q)] if os.path.exists(q) else []
    pending = [l for l in pending if l]
    out += ["## Queue (not started yet)", ""] + ([f"- `{l}`" for l in pending] or ["- (empty)"])
    open(os.path.join(WS, "LEADERBOARD.md"), "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
