"""Run/walk cue search: which hand-made window features still separate running from walking
on the smooth test rooms?  Train-side features only are used for fitting; test labels are used
only to measure (AUC), never to fit.

Usage: python analysis/rw_features.py
"""
import numpy as np, pandas as pd
from scipy.signal import hilbert, butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

FS = 100.0
d = np.load("data/cache/train.npz", allow_pickle=True)
t = np.load("data/cache/test.npz", allow_pickle=True)
main = np.load("aux/main_r10c_s0_steady.npz")["test"]


def feats(X, tv):
    out = []
    f = np.fft.rfftfreq(480, 1 / FS)
    hp = butter(4, 2.0, "highpass", fs=FS, output="sos")
    for x, n in zip(X.astype(np.float32), tv):
        x = x[:n] - x[:n].mean(0)
        x = np.pad(x, ((0, 480 - n), (0, 0)))
        P = (np.abs(np.fft.rfft(x, axis=0)) ** 2).mean(1)
        P = P / P[1:].sum()
        band = lambda a, b: P[(f >= a) & (f < b)].sum()
        # PC1 temporal pattern (common motion component)
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        pc1 = u[:, 0] * s[0]
        evr = s[0] ** 2 / (s ** 2).sum()
        # fluctuation envelope of the >2 Hz part, averaged over columns
        xh = sosfiltfilt(hp, x, axis=0)
        env = np.abs(hilbert(xh, axis=0)).mean(1)
        env = env - env.mean()
        E = np.abs(np.fft.rfft(env)) ** 2
        m = (f >= 0.6) & (f < 4.5)
        cad_env = f[m][np.argmax(E[m])]
        cad_env_str = E[m].max() / (E[(f > 0.2) & (f < 10)].sum() + 1e-9)
        # autocorrelation periodicity of the envelope
        ac = np.correlate(env, env, "full")[479:] / (env @ env + 1e-9)
        lag = np.arange(480) / FS
        mm = (lag >= 0.2) & (lag <= 1.5)
        ac_peak_lag = lag[mm][np.argmax(ac[mm])]
        ac_peak = ac[mm].max()
        # dominant frequency of the raw signal in 0.5-5 Hz
        cad_raw = f[m][np.argmax(P[m])]
        # spectral centroid below 12 Hz (robust to missing HF)
        mlo = (f > 0.3) & (f < 12)
        cent_lo = (f[mlo] * P[mlo]).sum() / P[mlo].sum()
        # crest / burstiness of the motion envelope
        env_raw = np.abs(hilbert(xh, axis=0)).mean(1)
        burst = env_raw.std() / (env_raw.mean() + 1e-9)
        # kurtosis of first difference (impulsive foot strikes)
        dx = np.diff(x, axis=0)
        kurt = ((dx - dx.mean(0)) ** 4).mean(0) / (dx.var(0) ** 2 + 1e-9)
        # cross-link correlation of the >2 Hz part (4 links x 16 bins)
        L = xh.reshape(480, 4, 16).mean(2)
        cl = np.corrcoef(L.T)[np.triu_indices(4, 1)].mean()
        out.append(dict(b_lt05=band(0, .5), b05_15=band(.5, 1.5), b15_3=band(1.5, 3), b3_5=band(3, 5),
                        b5_12=band(5, 12), b_gt12=band(12, 51), cad_env=cad_env, cad_env_str=cad_env_str,
                        ac_lag=ac_peak_lag, ac_peak=ac_peak, cad_raw=cad_raw, cent_lo=cent_lo, burst=burst,
                        kurt=np.median(kurt), pc1_evr=evr, xlink=cl))
    return pd.DataFrame(out)


def auc(y, s):
    a = roc_auc_score(y, s)
    return max(a, 1 - a), "+" if a >= .5 else "-"


df = pd.read_csv("data/labeled.csv")
tr = np.where(np.isin(d["label"], [1, 3]))[0]
te = np.where(np.isin(t["label"], [1, 3]))[0]
Ftr = feats(d["x"][tr], d["tvalid"][tr]); Fte = feats(t["x"][te], t["tvalid"][te])
ytr = (d["label"][tr] == 1).astype(int); yte = (t["label"][te] == 1).astype(int)
dtr = d["ncols"][tr]; dte = t["ncols"][te]; utr = df.user_group.values[tr]
pred = main[te].argmax(1)
grp = np.where(yte == 0, "test_walk", np.where(pred == 1, "test_run_caught", "test_run_missed"))
Ftr.to_csv("analysis/rw_feats_train.csv", index=False); Fte.to_csv("analysis/rw_feats_test.csv", index=False)

pd.set_option("display.width", 250, "display.precision", 3)
for dev in (56, 232):
    print(f"\n===== device {dev}-col =====")
    a, b = Ftr[dtr == dev], Fte[dte == dev]
    g = pd.concat([a.assign(g=np.where(ytr[dtr == dev] == 1, "train_run", "train_walk")),
                   b.assign(g=grp[dte == dev])])
    print(g.groupby("g").median().T)
    rows = []
    for c in Ftr.columns:
        per_user = [auc(ytr[(dtr == dev) & (utr == u)], a[c][utr[dtr == dev] == u])[0] for u in np.unique(utr)
                    if len(np.unique(ytr[(dtr == dev) & (utr == u)])) == 2]
        rows.append(dict(feat=c, train_auc="%.3f%s" % auc(ytr[dtr == dev], a[c]),
                         train_user_min="%.3f" % min(per_user), test_auc="%.3f%s" % auc(yte[dte == dev], b[c])))
    print(pd.DataFrame(rows).to_string(index=False))
    # simple LR fitted on train only
    sc = StandardScaler().fit(a); lr = LogisticRegression(C=0.3, max_iter=2000).fit(sc.transform(a), ytr[dtr == dev])
    s = lr.predict_proba(sc.transform(b))[:, 1]
    print("LR(train-only) test run/walk AUC: %.3f   main model AUC: %.3f" %
          (roc_auc_score(yte[dte == dev], s),
           roc_auc_score(yte[dte == dev], main[te][dte == dev][:, 1] / (main[te][dte == dev][:, [1, 3]].sum(1)))))
    print("LR on missed-run vs walk only: %.3f" % roc_auc_score(
        (grp[dte == dev] == "test_run_missed")[grp[dte == dev] != "test_run_caught"],
        s[grp[dte == dev] != "test_run_caught"]))
