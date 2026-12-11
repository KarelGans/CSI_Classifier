"""Train one model and log VAL and TEST macro-F1 every epoch.

Re-implementation of Karel's recipe from KAREL_METHODS_SUMMARY.md (the original code is not in
this workspace). Default flags = R10C: ConvNeXt-Nano + link consistency 0.5 + cross-user blend.

  --fold 0..5  : leave-one-user-out, fold k holds out user u(k+1)  -> val = that user
  --fold full  : train on all 6 users (Karel's final model)          -> no val (logged as nan)
TEST = data/test with labels from data/val.csv. It is only scored, never trained on.

Outputs in runs/<exp>/<fold>_s<seed>/:
  log.csv          one row per epoch (val/test macro-F1 for EMA and raw weights, per-class test F1)
  probs.npz        per-epoch softmax probabilities for val and test (EMA and raw)
  best_test.pt     weights of the epoch with the best test macro-F1 (EMA or raw, whichever won)
  last_ema.pt      EMA weights after the last epoch (Karel's choice of model)
"""
import argparse, json, math, os, time, copy
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
from sklearn.metrics import f1_score

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ["jumping", "running", "seated", "walking", "waving"]
USERS = ["u1", "u2", "u3", "u4", "u5", "u6"]
T, L, S = 480, 4, 16

p = argparse.ArgumentParser()
p.add_argument("--exp", required=True)
p.add_argument("--fold", default="0")
p.add_argument("--seed", type=int, default=0, help="data order + augmentation")
p.add_argument("--init_seed", type=int, default=100, help="head init; fold k uses init_seed+k")
p.add_argument("--backbone", default="convnext_nano.in12k_ft_in1k")
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--bs", type=int, default=64)
p.add_argument("--lr", type=float, default=4e-4, help="head lr")
p.add_argument("--bb_mult", type=float, default=0.25, help="backbone lr multiplier")
p.add_argument("--wd", type=float, default=0.05)
p.add_argument("--warmup", type=float, default=2.0, help="warm-up epochs")
p.add_argument("--ls", type=float, default=0.05, help="label smoothing")
p.add_argument("--cw_pow", type=float, default=0.5, help="class weight = freq^-cw_pow")
p.add_argument("--drop", type=float, default=0.3)
p.add_argument("--drop_path", type=float, default=0.1)
p.add_argument("--ema", type=float, default=0.998)
p.add_argument("--norm", default="dynamic_window", choices=["dynamic_window", "dynamic_sub", "dynamic_dev"])
p.add_argument("--width", type=int, default=128, help="subcarrier width fed to the CNN (64 -> upsampled)")
p.add_argument("--lc", type=float, default=0.5, help="link-consistency weight (0 = off)")
p.add_argument("--xpmix_p", type=float, default=0.5, help="share of windows blended with a same-activity window of another user")
p.add_argument("--aug", type=float, default=1.0, help="global multiplier on augmentation probabilities")
p.add_argument("--mix_p", type=float, default=0.5, help="prob. of mixup / time-cutmix per batch")
p.add_argument("--lp_fixed", type=float, default=0, help="low-pass cutoff (Hz) applied to EVERY window, train and test, in preprocessing (0 = off)")
p.add_argument("--aug_lp", type=float, default=0, help="prob. of random low-pass augmentation (training only)")
p.add_argument("--lp_min", type=float, default=3.0)
p.add_argument("--lp_max", type=float, default=30.0)
p.add_argument("--aug_eq", type=float, default=0, help="prob. of random smooth spectral-shape (EQ) augmentation (training only)")
p.add_argument("--stretch", type=float, default=1.25, help="max time-stretch factor; rate in [1/s, s]; 1 = no stretch")
p.add_argument("--preemph", type=float, default=0, help="pre-emphasis y[t] = x[t] - a*x[t-1] on EVERY window, train and test (0 = off)")
p.add_argument("--drop_ud", default="", help='training windows to leave out: user[:device[:class]], e.g. "u2:56", "u3", "u2:56:3"')
p.add_argument("--oversample", default="", help='per-user sampling weight, e.g. "u2:3" or "u2:3,u4:2" (others 1)')
p.add_argument("--noise_max", type=float, default=0.1, help="max sigma of the gaussian-noise augmentation")
p.add_argument("--dann", type=float, default=0, help="user-adversarial (gradient reversal) loss weight; 0 = off")
p.add_argument("--hp_fixed", type=float, default=0, help="high-pass cutoff (Hz, Butterworth order 2) on EVERY window, train and test (0 = off)")
p.add_argument("--norm_band", type=float, default=0, help="dynamic_window: scale by the RMS of the content above this frequency (Hz) only (0 = all)")
p.add_argument("--cm", default="none", choices=["none", "pc1_232", "pc1_all"],
               help="per-window removal of the first principal component (common-mode noise), fixed preprocessing")
p.add_argument("--pca_k", type=int, default=0, help="per-window PCA denoising: keep the top-K components (0 = off), fixed preprocessing")
p.add_argument("--aug_resid", type=float, default=0, help="prob. of noise-floor augmentation: x = lowrank + a*(x - lowrank), training only")
p.add_argument("--resid_k", type=int, default=8, help="rank of the low-rank part for --aug_resid")
p.add_argument("--resid_min", type=float, default=0.0)
p.add_argument("--resid_max", type=float, default=1.3)
p.add_argument("--aug_tilt", type=float, default=0, help="prob. of gentle 1st-order smoothing (cutoff log-U[tilt_min, tilt_max] Hz), training only")
p.add_argument("--tilt_min", type=float, default=4.0)
p.add_argument("--tilt_max", type=float, default=20.0)
p.add_argument("--aug_env", type=float, default=0, help="prob. of spectral-envelope transplant from a random training window (Fourier-style DG aug)")
p.add_argument("--subset", default="", help='train a specialist on these classes only, e.g. "1,3" = running vs walking')
p.add_argument("--main", default="", help="npz with fixed 5-class probs (test, val) of a main model; the specialist re-splits its subset mass")
p.add_argument("--kd", default="", help="comma-separated teacher checkpoints (same backbone/preprocessing) for online distillation; training only")
p.add_argument("--kd_w", type=float, default=0.5, help="loss = (1-kd_w)*CE + kd_w*KD")
p.add_argument("--kd_t", type=float, default=2.0, help="distillation temperature")
p.add_argument("--supcon", type=float, default=0, help="cross-user supervised contrastive loss weight (0 = off)")
p.add_argument("--supcon_t", type=float, default=0.1, help="temperature of --supcon")
p.add_argument("--swa_start", type=int, default=0, help="dense uniform average of raw weights from this epoch on, scored as a 3rd model (0 = off)")
p.add_argument("--tta", default="4", choices=["1", "4", "8"])
p.add_argument("--save_probs", type=int, default=1)
p.add_argument("--compile", type=int, default=1)
args = p.parse_args()

dev = torch.device("cuda")
# The GPU is shared with other users' jobs: cap this process so it fails itself instead of
# squeezing them (env CSI_MEM_GB, default 14 GB).
_cap = float(os.environ.get("CSI_MEM_GB", "14")) * 2**30
torch.cuda.set_per_process_memory_fraction(min(1.0, _cap / torch.cuda.get_device_properties(0).total_memory))
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
fold = args.fold
run_dir = os.path.join(WS, "runs", args.exp, f"{'full' if fold == 'full' else 'fold' + fold}_s{args.seed}")
os.makedirs(run_dir, exist_ok=True)
json.dump(vars(args), open(os.path.join(run_dir, "args.json"), "w"), indent=1)

# ------------------------------------------------------------------ data
def load(split):
    z = np.load(os.path.join(WS, "data", "cache", f"{split}.npz"), allow_pickle=True)
    return {k: z[k] for k in z.files}

tr, te = load("train"), load("test")


FREQ = torch.fft.rfftfreq(T, 1 / 100).to(dev)          # 0 .. 50 Hz, 241 bins


_edges = [0.2, 0.5, 1, 2, 4, 8, 16, 32, 50.01]
ENV_M = torch.stack([((FREQ >= lo) & (FREQ < hi)).float() / ((FREQ >= lo) & (FREQ < hi)).float().sum()
                     for lo, hi in zip(_edges[:-1], _edges[1:])])                    # (8, F) band averaging
_cent = torch.tensor([math.sqrt(lo * hi) for lo, hi in zip(_edges[:-1], _edges[1:])], device=dev).log()
_lf = FREQ.clamp_min(0.2).log().clamp(_cent[0], _cent[-1])
_pos = torch.searchsorted(_cent, _lf).clamp(1, 7)
_w = (_lf - _cent[_pos - 1]) / (_cent[_pos] - _cent[_pos - 1])
ENV_I = torch.zeros(8, len(FREQ), device=dev)                                         # (8, F) linear interp in log-f
ENV_I[_pos - 1, torch.arange(len(FREQ), device=dev)] = 1 - _w
ENV_I[_pos, torch.arange(len(FREQ), device=dev)] += _w


def butter(fc, order=4):
    """Butterworth magnitude response, fc: (B,) cutoff in Hz -> (B, F)."""
    return 1 / torch.sqrt(1 + (FREQ[None, :] / fc[:, None]) ** (2 * order))


def spectral(x, H):
    """Filter x (B, T, C) along time with magnitude response H (B, F)."""
    return torch.fft.irfft(torch.fft.rfft(x, dim=1) * H[:, :, None], n=T, dim=1)


def lowrank(x, k):
    """Per-window rank-k approximation of x (N, T, C) over the subcarrier axis."""
    U, Sv, Vh = torch.linalg.svd(x, full_matrices=False)
    return (U[:, :, :k] * Sv[:, None, :k]) @ Vh[:, :k, :]


def normalise(x, tvalid, ncols):
    """x: (N, T, 64) float32 on GPU. Statistics on valid steps only; padding stays 0."""
    m = (torch.arange(T, device=x.device)[None, :] < tvalid[:, None]).float()[..., None]  # (N,T,1)
    n = tvalid.float()[:, None, None]
    mu = (x * m).sum(1, keepdim=True) / n                  # per-subcarrier temporal mean
    x = (x - mu) * m                                      # dynamic part only
    if args.preemph > 0:                                  # same fixed filter for train and test
        a_ = args.preemph
        x = torch.cat([x[:, :1] * (1 - a_), x[:, 1:] - a_ * x[:, :-1]], 1) * m
    if args.lp_fixed > 0:                                 # same fixed filter for train and test
        x = spectral(x, butter(torch.full((len(x),), args.lp_fixed, device=x.device))) * m
    if args.hp_fixed > 0:                                 # same fixed filter for train and test
        Hh = 1 / torch.sqrt(1 + (args.hp_fixed / FREQ.clamp_min(1e-3)) ** 4)
        x = spectral(x, Hh[None].expand(len(x), -1)) * m
    if args.cm != "none":                                 # same per-window rule for train and test
        U, Sv, Vh = torch.linalg.svd(x, full_matrices=False)
        pc1 = (U[:, :, :1] * Sv[:, None, :1]) @ Vh[:, :1, :]
        sel = (ncols == 232) if args.cm == "pc1_232" else torch.ones_like(ncols, dtype=torch.bool)
        x = torch.where(sel[:, None, None], x - pc1, x)
    if args.pca_k > 0:                                    # same per-window rule for train and test
        x = lowrank(x, args.pca_k)
    if args.norm == "dynamic_window" and args.norm_band > 0:   # one scalar per window, from the band above norm_band
        Xf = torch.fft.rfft(x, dim=1)
        Xf[:, FREQ < args.norm_band] = 0
        xb_ = torch.fft.irfft(Xf, n=T, dim=1) * m
        sd = ((xb_ ** 2).sum((1, 2), keepdim=True) / (n * x.shape[2])).sqrt()
        return x / (sd + 1e-6)
    if args.norm == "dynamic_window":                      # one scalar per window
        sd = ((x ** 2).sum((1, 2), keepdim=True) / (n * x.shape[2])).sqrt()
        return x / (sd + 1e-6)
    if args.norm == "dynamic_sub":                         # per subcarrier
        sd = ((x ** 2).sum(1, keepdim=True) / n).sqrt()
        return x / (sd + 1e-6)
    return x                                               # dynamic_dev: scaled per device below


def to_gpu(d):
    x = torch.from_numpy(d["x"].astype(np.float32)).to(dev)
    tv = torch.from_numpy(d["tvalid"].astype(np.int64)).to(dev)
    nc = torch.from_numpy(d["ncols"].astype(np.int64)).to(dev)
    out = []
    for s in range(0, len(x), 1024):
        out.append(normalise(x[s:s + 1024], tv[s:s + 1024], nc[s:s + 1024]))
    return torch.cat(out), nc


Xtr_all, NCtr = to_gpu(tr)
Xte, NCte = to_gpu(te)
if args.norm == "dynamic_dev":   # one global scale per device type, fitted on training windows
    for n in (56, 232):
        sd = Xtr_all[NCtr == n].pow(2).mean().sqrt()
        Xtr_all[NCtr == n] /= sd
        Xte[NCte == n] /= sd
SUB = [int(c) for c in args.subset.split(",")] if args.subset else list(range(5))
NC = len(SUB)
lab_map = np.full(5, -1, dtype=np.int64); lab_map[SUB] = np.arange(NC)
ytr_all = torch.from_numpy(lab_map[tr["label"]]).to(dev)        # -1 for classes outside the subset
yte = te["label"]
users = np.array([USERS.index(u) for u in tr["user"]])

if fold == "full":
    tr_idx, va_idx = np.arange(len(users)), np.array([], dtype=int)
else:
    k = int(fold)
    tr_idx, va_idx = np.where(users != k)[0], np.where(users == k)[0]
if args.drop_ud:   # leave out some (user, device) groups from TRAINING (val/test untouched)
    keep = np.ones(len(tr_idx), dtype=bool)
    for item in filter(None, args.drop_ud.split(",")):
        parts = item.split(":")                      # user[:device[:class]]
        hit = users[tr_idx] == USERS.index(parts[0])
        if len(parts) > 1 and parts[1]:
            hit &= tr["ncols"][tr_idx] == int(parts[1])
        if len(parts) > 2:
            hit &= tr["label"][tr_idx] == int(parts[2])
        keep &= ~hit
    tr_idx = tr_idx[keep]
if args.subset:   # specialist: train only on windows of the subset classes
    tr_idx = tr_idx[np.isin(tr["label"][tr_idx], SUB)]
Xtr, ytr = Xtr_all[tr_idx], ytr_all[tr_idx]
utr = users[tr_idx]
TRU = np.unique(utr); NU = len(TRU)                       # training users -> 0..NU-1 (DANN targets)
uidx_of = np.full(len(USERS), -1, dtype=np.int64); uidx_of[TRU] = np.arange(NU)
samp_w = np.ones(len(tr_idx))                             # per-window sampling weight (--oversample)
for item in filter(None, args.oversample.split(",")):
    un, wv = item.split(":"); samp_w[utr == USERS.index(un)] = float(wv)
samp_p = samp_w / samp_w.sum()
LRtr = None
if args.aug_resid > 0:   # low-rank part of each TRAINING window (training users only)
    LRtr = torch.cat([lowrank(Xtr[s:s + 1024], args.resid_k) for s in range(0, len(Xtr), 1024)]).half()
Xva, yva = Xtr_all[va_idx], tr["label"][va_idx]
ytr_np = ytr.cpu().numpy()
print(f"fold {fold}: train {len(tr_idx)}  val {len(va_idx)}  test {len(yte)}", flush=True)

# partner pools for the same-activity cross-user blend: label c, any user except u
pools = {(c, u): np.where((ytr_np == c) & (utr != u))[0] for c in range(NC) for u in np.unique(utr)}

freq = np.bincount(ytr_np, minlength=NC) / len(ytr_np)
cw = torch.tensor(freq ** -args.cw_pow, dtype=torch.float32, device=dev)
cw = cw / (cw * torch.tensor(freq, device=dev, dtype=torch.float32)).sum()   # weighted mean = 1

# ------------------------------------------------------------------ augmentation (GPU)
def interp_gather(x, pos, dim):
    """Linear interpolation of x at fractional positions pos along dim (pos broadcastable)."""
    n = x.shape[dim]
    p0 = pos.floor().clamp(0, n - 1)
    w = (pos - p0)
    p1 = (p0 + 1).clamp(0, n - 1)
    a = torch.gather(x, dim, p0.long().expand_as(x) if p0.shape != x.shape else p0.long())
    b = torch.gather(x, dim, p1.long().expand_as(x) if p1.shape != x.shape else p1.long())
    return a + (b - a) * w


def augment(x, y, uids, g, bt=None):
    """x: (B, T, 64) normalised windows; y: (B,) int labels. Returns x, soft targets (B,5)."""
    B = x.shape[0]
    a = args.aug
    r = lambda: torch.rand(B, device=dev, generator=g)
    utgt = F.one_hot(torch.from_numpy(uidx_of[uids]).to(dev), NU).float()      # user soft targets (DANN)
    # 0) noise-floor augmentation: rescale the part outside the window's top-k subspace, restore RMS
    if args.aug_resid > 0:
        lr_ = LRtr[bt].float()
        al = torch.empty(B, 1, 1, device=dev).uniform_(args.resid_min, args.resid_max, generator=g)
        al = torch.where((r() < args.aug_resid)[:, None, None], al, torch.ones_like(al))
        rms0 = x.pow(2).mean((1, 2), keepdim=True).sqrt()
        x = lr_ + al * (x - lr_)
        x = x * (rms0 / (x.pow(2).mean((1, 2), keepdim=True).sqrt() + 1e-6))
    # 1) same-activity cross-user blend (xpmix)
    if args.xpmix_p > 0:
        sel = (r() < args.xpmix_p).cpu().numpy()
        yn = y.cpu().numpy()
        part = np.array([np.random.choice(pools[(yn[i], uids[i])]) if sel[i] else -1 for i in range(B)])
        if sel.any():
            lam = torch.rand(int(sel.sum()), 1, 1, device=dev, generator=g)       # Beta(1,1)
            si = torch.from_numpy(np.where(sel)[0]).to(dev)
            x = x.clone()
            x[si] = lam * x[si] + (1 - lam) * Xtr[torch.from_numpy(part[sel]).to(dev)]
            pu = F.one_hot(torch.from_numpy(uidx_of[utr[part[sel]]]).to(dev), NU).float()
            utgt[si] = lam[:, :, 0] * utgt[si] + (1 - lam[:, :, 0]) * pu
    # 1a) spectral-envelope transplant: give the window the smooth (8-band) spectral envelope of a random
    #     training window of any class/user/device, partially (lambda ~ U(0,1)); fine structure is kept
    if args.aug_env > 0:
        sel = r() < args.aug_env
        if sel.any():
            j = torch.randint(0, len(Xtr), (B,), device=dev, generator=g)
            Xi, Xj = torch.fft.rfft(x, dim=1), torch.fft.rfft(Xtr[j], dim=1)
            pi, pj = Xi.abs().pow(2).mean(2), Xj.abs().pow(2).mean(2)            # (B, F)
            lenv_i = torch.log(ENV_M @ pi.t()).t() ; lenv_j = torch.log(ENV_M @ pj.t()).t()   # (B, 8) log band power
            d_ = (lenv_j - lenv_i) @ ENV_I                                         # (B, F) interpolated log-ratio
            lam = torch.rand(B, 1, device=dev, generator=g) * sel[:, None].float()
            H = torch.exp(0.5 * lam * d_)
            H[:, 0] = 1
            rms0 = x.pow(2).mean((1, 2), keepdim=True).sqrt()
            x = torch.fft.irfft(Xi * H[:, :, None], n=T, dim=1)
            x = x * (rms0 / (x.pow(2).mean((1, 2), keepdim=True).sqrt() + 1e-6))
    # 1a') gentle smoothing (1st-order low-pass): makes training windows as smooth as the test rooms
    if args.aug_tilt > 0:
        fc = torch.exp(torch.empty(B, device=dev).uniform_(math.log(args.tilt_min), math.log(args.tilt_max), generator=g))
        Ht = 1 / torch.sqrt(1 + (FREQ[None, :] / fc[:, None]) ** 2)
        Ht = torch.where((r() < args.aug_tilt)[:, None], Ht, torch.ones_like(Ht))
        rms0 = x.pow(2).mean((1, 2), keepdim=True).sqrt()
        x = spectral(x, Ht)
        x = x * (rms0 / (x.pow(2).mean((1, 2), keepdim=True).sqrt() + 1e-6))
    # 1b) spectral-shape augmentation: random low-pass and/or random smooth EQ, then restore RMS
    if args.aug_lp > 0 or args.aug_eq > 0:
        H = torch.ones(B, len(FREQ), device=dev)
        if args.aug_lp > 0:
            lo, hi = math.log(args.lp_min), math.log(args.lp_max)
            fc = torch.exp(torch.empty(B, device=dev).uniform_(lo, hi, generator=g))
            sel = (r() < args.aug_lp)[:, None]
            H = torch.where(sel, H * butter(fc), H)
        if args.aug_eq > 0:
            knots = 0.5 * torch.randn(B, 1, 6, device=dev, generator=g)       # log-gain at 6 log-spaced freqs
            lf = torch.log(FREQ.clamp_min(0.2))
            pos = (lf - lf.min()) / (lf.max() - lf.min()) * 5                 # 0..5
            i0 = pos.floor().long().clamp(0, 4); w = pos - i0
            kn = knots[:, 0]
            eq = torch.exp(kn[:, i0] * (1 - w) + kn[:, i0 + 1] * w)          # (B, F)
            sel = (r() < args.aug_eq)[:, None]
            H = torch.where(sel, H * eq, H)
        rms0 = x.pow(2).mean((1, 2), keepdim=True).sqrt()
        x = spectral(x, H)
        x = x * (rms0 / (x.pow(2).mean((1, 2), keepdim=True).sqrt() + 1e-6))
    x = x.view(B, T, L, S)
    # 2) time: reversal, circular shift + stretch (one resampling)
    flip = (r() < 0.5 * a)[:, None, None, None]
    x = torch.where(flip, x.flip(1), x)
    do = (r() < 0.8 * a)
    ls_ = math.log(args.stretch)
    rate = torch.exp(torch.empty(B, device=dev).uniform_(-ls_, ls_, generator=g)) if ls_ > 0 else torch.ones(B, device=dev)
    rate = torch.where(do, rate, torch.ones_like(rate))
    off = torch.where(do, torch.rand(B, device=dev, generator=g) * T, torch.zeros_like(rate))
    pos = (torch.arange(T, device=dev)[None, :] * rate[:, None] + off[:, None]) % T        # (B,T)
    p0 = pos.floor()
    w = (pos - p0)[:, :, None, None]
    i0 = p0.long()[:, :, None, None].expand(B, T, L, S)
    i1 = ((p0.long() + 1) % T)[:, :, None, None].expand(B, T, L, S)
    x = torch.gather(x, 1, i0) * (1 - w) + torch.gather(x, 1, i1) * w
    # 3) links: shuffle, drop one
    perm = torch.argsort(torch.rand(B, L, device=dev, generator=g), 1)
    shuf = (r() < 0.5 * a)[:, None]
    perm = torch.where(shuf, perm, torch.arange(L, device=dev)[None].expand(B, L))
    x = torch.gather(x, 2, perm[:, None, :, None].expand(B, T, L, S))
    drop = (r() < 0.2 * a)
    dl = torch.randint(0, L, (B,), device=dev, generator=g)
    keep = 1 - (F.one_hot(dl, L).float() * drop[:, None].float())
    x = x * keep[:, None, :, None]
    # 4) per link: subcarrier flip, zoom + shift
    lf = (torch.rand(B, L, device=dev, generator=g) < 0.3 * a)[:, None, :, None]
    x = torch.where(lf, x.flip(3), x)
    zs = (torch.rand(B, L, device=dev, generator=g) < 0.5 * a)
    zoom = torch.exp(torch.empty(B, L, device=dev).uniform_(math.log(0.8), math.log(1.25), generator=g))
    shift = torch.empty(B, L, device=dev).uniform_(-2, 2, generator=g)
    zoom = torch.where(zs, zoom, torch.ones_like(zoom))
    shift = torch.where(zs, shift, torch.zeros_like(shift))
    k = torch.arange(S, device=dev).float()
    spos = ((k[None, None, :] - (S - 1) / 2) / zoom[..., None] + (S - 1) / 2 + shift[..., None]).clamp(0, S - 1)
    spos = spos[:, None].expand(B, T, L, S)
    x = interp_gather(x, spos, 3)
    x = x.reshape(B, T, L * S)
    # 5) smooth per-subcarrier gain, gaussian noise
    gn = (r() < 0.5 * a)[:, None, None]
    knots = 1 + 0.2 * torch.randn(B, 1, 8, device=dev, generator=g)
    gain = F.interpolate(knots, size=L * S, mode="linear", align_corners=True)           # (B,1,64)
    x = torch.where(gn, x * gain, x)
    nz = (r() < 0.5 * a)[:, None, None]
    sig = torch.rand(B, 1, 1, device=dev, generator=g) * args.noise_max
    x = torch.where(nz, x + sig * torch.randn(x.shape, device=dev, generator=g), x)
    # 6) time and subcarrier masks
    for _ in range(2):
        tm = (r() < 0.3 * a)
        ln = (torch.rand(B, device=dev, generator=g) * 48).long()
        st = (torch.rand(B, device=dev, generator=g) * T).long()
        t = torch.arange(T, device=dev)[None]
        mask = tm[:, None] & (t >= st[:, None]) & (t < (st + ln)[:, None])
        x = x.masked_fill(mask[:, :, None], 0)
        sm = (r() < 0.3 * a)
        ln = (torch.rand(B, device=dev, generator=g) * 8).long()
        st = (torch.rand(B, device=dev, generator=g) * (L * S)).long()
        c = torch.arange(L * S, device=dev)[None]
        mask = sm[:, None] & (c >= st[:, None]) & (c < (st + ln)[:, None])
        x = x.masked_fill(mask[:, None, :], 0)
    # 7) soft targets with label smoothing; mixup or time-cutmix per batch
    tgt = F.one_hot(y, NC).float() * (1 - args.ls) + args.ls / NC
    u = torch.rand(1, generator=g, device=dev).item()
    augment.mixed = u < args.mix_p * a
    if u < args.mix_p * a:
        j = torch.randperm(B, device=dev, generator=g)
        if u < args.mix_p * a / 2:     # mixup
            lam = float(np.random.beta(0.4, 0.4))
            x = lam * x + (1 - lam) * x[j]
            tgt = lam * tgt + (1 - lam) * tgt[j]
            utgt = lam * utgt + (1 - lam) * utgt[j]
        else:                          # time-cutmix: replace a time segment
            lam = float(np.random.beta(1.0, 1.0))
            ln = int(round((1 - lam) * T))
            st = np.random.randint(0, T - ln + 1)
            x = x.clone()
            x[:, st:st + ln] = x[j, st:st + ln]
            lam = 1 - ln / T
            tgt = lam * tgt + (1 - lam) * tgt[j]
            utgt = lam * utgt + (1 - lam) * utgt[j]
    return x, tgt, utgt


# ------------------------------------------------------------------ model
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = timm.create_model(args.backbone, pretrained=True, num_classes=NC, in_chans=1,
                                   drop_rate=args.drop, drop_path_rate=args.drop_path)

    def forward(self, x):                      # x: (B, T, 64)
        B = x.shape[0]
        if args.width != L * S:                # upsample each link separately (no cross-link blur)
            x = x.view(B, T, L, S).permute(0, 2, 1, 3)                       # (B, L, T, S)
            x = F.interpolate(x, size=(T, args.width // L), mode="bilinear", align_corners=False)
            x = x.permute(0, 2, 1, 3).reshape(B, T, args.width)
        x = x[:, None].contiguous(memory_format=torch.channels_last)
        if self.training and (args.dann > 0 or args.supcon > 0):   # pooled features for the auxiliary heads
            feats = self.m.forward_head(self.m.forward_features(x), pre_logits=True)
            return self.m.head.fc(feats), feats
        return self.m(x)


teachers = []
for tp in filter(None, args.kd.split(",")):   # frozen teachers (training only, not part of the inference model)
    tn = Net().to(dev).to(memory_format=torch.channels_last).eval()
    tn.load_state_dict(torch.load(os.path.join(WS, tp), map_location="cpu"))
    for q in tn.parameters():
        q.requires_grad_(False)
    teachers.append(tn)
    print("teacher", tp, flush=True)
torch.manual_seed(args.init_seed + (0 if fold == "full" else int(fold)))
model = Net().to(dev).to(memory_format=torch.channels_last)
nparams = sum(p.numel() for p in model.parameters())
assert nparams <= 15_000_000, nparams
print(f"params {nparams:,}", flush=True)
ema = copy.deepcopy(model).eval()
for q in ema.parameters():
    q.requires_grad_(False)
ema_p, model_p = list(ema.parameters()), list(model.parameters())
swa = None
if args.swa_start > 0:
    swa = copy.deepcopy(model).eval()
    for q in swa.parameters():
        q.requires_grad_(False)
    swa_p, swa_n = list(swa.parameters()), 0

def groups(params_named, lr):
    d, nd = [], []
    for n, p_ in params_named:
        (nd if p_.ndim <= 1 else d).append(p_)
    return [{"params": d, "lr": lr, "weight_decay": args.wd}, {"params": nd, "lr": lr, "weight_decay": 0.0}]
pg = groups([(n, p_) for n, p_ in model.named_parameters() if n.startswith("m.head")], args.lr) + \
     groups([(n, p_) for n, p_ in model.named_parameters() if not n.startswith("m.head")], args.lr * args.bb_mult)
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)
    @staticmethod
    def backward(ctx, gr):
        return -ctx.lam * gr, None
uhead = None
phead = None
if args.supcon > 0:   # training-only projection head for the contrastive loss (not in the inference model)
    phead = nn.Sequential(nn.Linear(model.m.num_features, 256), nn.GELU(), nn.Linear(256, 128)).to(dev)
    pg_extra = list(phead.named_parameters())
if args.dann > 0:   # training-only user classifier; not part of the inference model (not in the 15M count)
    uhead = nn.Linear(model.m.num_features, NU).to(dev)
    pg += groups(list(uhead.named_parameters()), args.lr)
if phead is not None:
    pg += groups(pg_extra, args.lr)
for g_ in pg:
    g_["base_lr"] = g_["lr"]
opt = torch.optim.AdamW(pg, betas=(0.9, 0.999))
steps_per_epoch = len(tr_idx) // args.bs
total = steps_per_epoch * args.epochs
warm = int(args.warmup * steps_per_epoch)
def lr_at(s):
    if s < warm:
        return (s + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))

fwd = torch.compile(model) if args.compile else model
eval_fwd = {id(model): fwd, id(ema): torch.compile(ema) if args.compile else ema}
if swa is not None:
    eval_fwd[id(swa)] = torch.compile(swa) if args.compile else swa

# ------------------------------------------------------------------ eval
VIEWS = {"1": ["id"], "4": ["id", "tf", "sf", "tsf"],
         "8": ["id", "tf", "sf", "tsf", "lr", "lrt", "pf", "pft"]}[args.tta]
def view(x, v):
    B = x.shape[0]
    if v in ("tf", "tsf", "lrt", "pft"):
        x = x.flip(1)
    if v in ("sf", "tsf"):
        x = x.flip(2)
    if v in ("lr", "lrt"):                       # link order reversed
        x = x.view(B, T, L, S).flip(2).reshape(B, T, L * S)
    if v in ("pf", "pft"):                       # per-link subcarrier flip
        x = x.view(B, T, L, S).flip(3).reshape(B, T, L * S)
    return x

EB = 256
@torch.no_grad()
def predict(net, X):
    """TTA-averaged softmax. Batches are padded to a fixed size so the compiled graph is reused."""
    net.eval()
    f = eval_fwd[id(net)]
    out = []
    for s in range(0, len(X), EB):
        xb = X[s:s + EB]
        n = len(xb)
        if n < EB:
            xb = torch.cat([xb, xb.new_zeros(EB - n, *xb.shape[1:])])
        pr = 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for v in VIEWS:
                pr = pr + f(view(xb, v)).float().softmax(1)
        out.append((pr / len(VIEWS))[:n])
    return torch.cat(out).cpu().numpy() if out else np.zeros((0, NC), np.float32)

MAIN = np.load(os.path.join(WS, args.main)) if args.main else None


def to5(pr, split):
    """Specialist probs (N, NC) -> 5-class probs: the main model's mass on the subset classes is re-split."""
    if not args.subset:
        return pr
    P = MAIN[split].astype(np.float32).copy()
    if len(P) != len(pr):
        return np.full((len(pr), 5), np.nan, np.float32)
    s_ = P[:, SUB].sum(1, keepdims=True)
    P[:, SUB] = s_ * pr
    return P


def bin_auc(pr):
    """Test AUC of the specialist between its first two classes (e.g. running vs walking)."""
    from sklearn.metrics import roc_auc_score
    m = np.isin(yte, SUB[:2])
    return roc_auc_score(yte[m] == SUB[0], pr[m, 0] / (pr[m, 0] + pr[m, 1] + 1e-9)) if args.subset else float("nan")


def mf1(y, pr):
    return f1_score(y, pr.argmax(1), average="macro") if len(y) else float("nan")

# ------------------------------------------------------------------ train
g = torch.Generator(device=dev); g.manual_seed(args.seed)
np.random.seed(args.seed)
rng = np.random.default_rng(args.seed)
hist = {k: [] for k in ("test_ema", "test_raw", "val_ema", "val_raw") + (("test_swa", "val_swa") if swa is not None else ())}
log_path = os.path.join(run_dir, "log.csv")
cols = ["epoch", "lr", "loss", "val_f1", "test_f1", "val_f1_raw", "test_f1_raw"] + \
       [f"test_{c}" for c in CLASSES] + ["val_running", "sec", "val_f1_swa", "test_f1_swa", "test_auc_rw", "test_auc_rw_raw"]
with open(log_path, "w") as f:
    f.write(",".join(cols) + "\n")
best = (-1, None, None)
step = 0
for ep in range(1, args.epochs + 1):
    t0 = time.time()
    model.train()
    order = rng.choice(len(tr_idx), size=len(tr_idx), replace=True, p=samp_p) if args.oversample \
        else rng.permutation(len(tr_idx))
    tot, nb = 0.0, 0
    for b in range(steps_per_epoch):
        bi = order[b * args.bs:(b + 1) * args.bs]
        bt = torch.from_numpy(bi).to(dev)
        xb, tgt, utgt = augment(Xtr[bt], ytr[bt], utr[bi], g, bt)
        for g_ in opt.param_groups:
            g_["lr"] = g_["base_lr"] * lr_at(step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.lc > 0:   # link consistency: two complementary halves of the links
                B = xb.shape[0]
                pair = torch.randint(0, 3, (B,), device=dev, generator=g)
                # partner of link 0 is link pair+1; half A = {0, pair+1}, half B = the other two
                ma = F.one_hot(torch.zeros(B, dtype=torch.long, device=dev), L) + F.one_hot(pair + 1, L)
                mb = 1 - ma
                x4 = xb.view(B, T, L, S)
                xa = (x4 * ma[:, None, :, None]).reshape(B, T, L * S)
                xh = (x4 * mb[:, None, :, None]).reshape(B, T, L * S)
                out = fwd(torch.cat([xb, xa, xh]))
                logits, feats = (out if isinstance(out, tuple) else (out, None))
                lf, la, lb = logits.float().split(B)
                feats = feats[:B] if feats is not None else None
            else:
                out = fwd(xb)
                lf, feats = (out if isinstance(out, tuple) else (out, None))
                lf = lf.float()
        logp = lf.log_softmax(1)
        wts = tgt * cw[None]
        loss = -(wts * logp).sum() / wts.sum()
        if teachers:   # online distillation on the same augmented batch
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                pt_ = sum((tn(xb).float() / args.kd_t).softmax(1) for tn in teachers) / len(teachers)
            kdl = (pt_ * (pt_.clamp_min(1e-8).log() - (lf / args.kd_t).log_softmax(1))).sum(1).mean() * args.kd_t ** 2
            loss = (1 - args.kd_w) * loss + args.kd_w * kdl
        if args.lc > 0:
            pt = lf.detach().softmax(1)
            kl = lambda lo: (pt * (pt.clamp_min(1e-8).log() - lo.log_softmax(1))).sum(1).mean()
            loss = loss + args.lc * 0.5 * (kl(la) + kl(lb))
        if args.supcon > 0 and not augment.mixed:   # same activity + different user = positive pair
            z = F.normalize(phead(feats.float()), dim=1)
            sim = z @ z.t() / args.supcon_t
            Bn = sim.shape[0]
            eye = torch.eye(Bn, device=dev, dtype=torch.bool)
            yb = ytr[bt]
            ub = torch.from_numpy(utr[bi]).to(dev)
            pos = (yb[:, None] == yb[None, :]) & (ub[:, None] != ub[None, :]) & ~eye
            logp_ = sim.masked_fill(eye, -1e9).log_softmax(1)
            has = pos.any(1)
            if has.any():
                sc = -(logp_ * pos).sum(1)[has] / pos.sum(1)[has]
                loss = loss + args.supcon * sc.mean()
        if args.dann > 0:   # gradient reversal: backbone learns to hide the user identity
            pgr = step / max(1, total)
            glam = 2 / (1 + math.exp(-10 * pgr)) - 1
            ul = uhead(GRL.apply(feats.float(), glam))
            loss = loss + args.dann * (-(utgt * ul.log_softmax(1)).sum(1).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        step += 1
        d = min(args.ema, (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_lerp_(ema_p, model_p, 1 - d)
            for eb_, mb_ in zip(ema.buffers(), model.buffers()):   # BatchNorm statistics (backbones with BN)
                eb_.copy_(mb_)
            if swa is not None and ep >= args.swa_start and b % 4 == 0:   # dense average, every 4th step
                swa_n += 1
                torch._foreach_lerp_(swa_p, model_p, 1.0 / swa_n)
                for sb_, mb_ in zip(swa.buffers(), model.buffers()):
                    sb_.copy_(mb_)
        tot += loss.item() if b % 20 == 0 else 0; nb += 1 if b % 20 == 0 else 0
    t_train = time.time() - t0
    # ---- per-epoch evaluation: val (held-out user) and test, EMA and raw weights
    pte, ptr = predict(ema, Xte), predict(model, Xte)
    pve, pvr = predict(ema, Xva), predict(model, Xva)
    psw = (predict(swa, Xte), predict(swa, Xva)) if swa is not None and ep >= args.swa_start else None
    if swa is not None:
        psw = psw or (np.full_like(pte, np.nan), np.full_like(pve, np.nan))
    for k_, v_ in zip(hist, (pte, ptr, pve, pvr) + (psw or ())):
        hist[k_].append(v_.astype(np.float16))
    auc_e, auc_r = bin_auc(pte), bin_auc(ptr)
    pte, ptr, pve, pvr = to5(pte, "test"), to5(ptr, "test"), to5(pve, "val"), to5(pvr, "val")
    if psw is not None:
        psw = (to5(psw[0], "test"), to5(psw[1], "val"))
    te_f1, te_f1r, va_f1, va_f1r = mf1(yte, pte), mf1(yte, ptr), mf1(yva, pve), mf1(yva, pvr)
    pc = f1_score(yte, pte.argmax(1), average=None, labels=range(5))
    va_run = f1_score(yva, pve.argmax(1), average=None, labels=range(5))[1] if len(yva) else float("nan")
    sec = time.time() - t0
    te_f1s = mf1(yte, psw[0]) if swa is not None and ep >= args.swa_start else float("nan")
    va_f1s = mf1(yva, psw[1]) if swa is not None and ep >= args.swa_start else float("nan")
    row = [ep, opt.param_groups[0]["lr"], tot / max(nb, 1), va_f1, te_f1, va_f1r, te_f1r, *pc, va_run, sec, va_f1s, te_f1s, auc_e, auc_r]
    with open(log_path, "a") as f:
        f.write(",".join(f"{v:.5f}" if isinstance(v, float) else str(v) for v in row) + "\n")
    print(f"[{args.exp} {fold} s{args.seed}] ep {ep:2d} loss {tot / max(nb, 1):.4f} | "
          f"VAL F1 {va_f1:.4f} (raw {va_f1r:.4f}) | TEST F1 {te_f1:.4f} (raw {te_f1r:.4f}) | "
          f"test per-class " + " ".join(f"{c[:4]} {v:.3f}" for c, v in zip(CLASSES, pc)) +
          (f" | specialist test AUC {auc_e:.3f} (raw {auc_r:.3f})" if args.subset else "") + f" | {t_train:.0f}+{sec - t_train:.0f}s",
          flush=True)
    for f1v, net, tag in ((te_f1, ema, "ema"), (te_f1r, model, "raw"), (te_f1s, swa, "swa")):
        if net is None or np.isnan(f1v):
            continue
        if f1v > best[0]:
            best = (f1v, ep, tag)
            torch.save({k_: v_.detach().cpu() for k_, v_ in net.state_dict().items()},
                       os.path.join(run_dir, "best_test.pt"))
torch.save({k_: v_.detach().cpu() for k_, v_ in ema.state_dict().items()}, os.path.join(run_dir, "last_ema.pt"))
if args.save_probs:
    np.savez_compressed(os.path.join(run_dir, "probs.npz"), va_idx=va_idx,
                        **{k_: np.stack(v_) for k_, v_ in hist.items()})
summary = {"best_test_f1": best[0], "best_epoch": best[1], "best_weights": best[2],
           "last_test_f1_ema": te_f1, "last_val_f1_ema": va_f1, "params": nparams,
           "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
json.dump(summary, open(os.path.join(run_dir, "summary.json"), "w"), indent=1)
print("DONE", json.dumps(summary), flush=True)
