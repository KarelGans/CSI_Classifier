"""Weight soup: average the weights of several checkpoints that share the same initial weights
(same backbone, same init_seed + fold), then score the single averaged model on val and test.
The soup has the size of ONE model (14,953,205 params), so it stays within the 15M limit.

  python code/soup.py runs/r10c/fold0_s0/last_ema.pt runs/r10c/fold0_s1/last_ema.pt
Preprocessing settings are read from the first checkpoint's args.json; all members must match.
"""
import os, sys, json, numpy as np, torch, torch.nn.functional as F, timm
from sklearn.metrics import f1_score

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USERS = ["u1", "u2", "u3", "u4", "u5", "u6"]
T, L, S = 480, 4, 16
dev = torch.device("cuda")
ckpts = sys.argv[1:]
DEFAULTS = {"lp_fixed": 0, "preemph": 0}          # options added after the first runs; missing = off
A = [{**DEFAULTS, **json.load(open(os.path.join(os.path.dirname(c), "args.json")))} for c in ckpts]
KEYS = ["backbone", "norm", "width", "lp_fixed", "preemph", "fold", "init_seed"]
for a in A[1:]:
    for k in KEYS:
        assert a.get(k) == A[0].get(k), f"members differ in {k}: {a.get(k)} vs {A[0].get(k)}"
a = A[0]
assert a["norm"] == "dynamic_window", "soup.py only implements norm=dynamic_window"
FREQ = torch.fft.rfftfreq(T, 1 / 100).to(dev)


def prep(split):
    z = np.load(os.path.join(WS, "data", "cache", f"{split}.npz"), allow_pickle=True)
    x = torch.from_numpy(z["x"].astype(np.float32)).to(dev)
    tv = torch.from_numpy(z["tvalid"].astype(np.int64)).to(dev)
    m = (torch.arange(T, device=dev)[None, :] < tv[:, None]).float()[..., None]
    n = tv.float()[:, None, None]
    x = (x - (x * m).sum(1, keepdim=True) / n) * m
    if a.get("preemph", 0) > 0:
        p = a["preemph"]; x = torch.cat([x[:, :1] * (1 - p), x[:, 1:] - p * x[:, :-1]], 1) * m
    if a.get("lp_fixed", 0) > 0:
        H = 1 / torch.sqrt(1 + (FREQ / a["lp_fixed"]) ** 8)
        x = torch.fft.irfft(torch.fft.rfft(x, dim=1) * H[None, :, None], n=T, dim=1) * m
    x = x / (((x ** 2).sum((1, 2), keepdim=True) / (n * x.shape[2])).sqrt() + 1e-6)
    return x, z


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = timm.create_model(a["backbone"], pretrained=False, num_classes=5, in_chans=1)

    def forward(self, x):
        B = x.shape[0]
        if a["width"] != L * S:
            x = x.view(B, T, L, S).permute(0, 2, 1, 3)
            x = F.interpolate(x, size=(T, a["width"] // L), mode="bilinear", align_corners=False)
            x = x.permute(0, 2, 1, 3).reshape(B, T, a["width"])
        return self.m(x[:, None].contiguous(memory_format=torch.channels_last))


def view(x, v):
    if v in ("tf", "tsf"):
        x = x.flip(1)
    if v in ("sf", "tsf"):
        x = x.flip(2)
    return x


@torch.no_grad()
def predict(net, X):
    out = []
    for s in range(0, len(X), 256):
        xb, pr = X[s:s + 256], 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for v in ("id", "tf", "sf", "tsf"):
                pr = pr + net(view(xb, v)).float().softmax(1)
        out.append(pr / 4)
    return torch.cat(out).cpu().numpy()


sd = [torch.load(c, map_location="cpu") for c in ckpts]
avg = {k: sum(s[k].float() for s in sd) / len(sd) for k in sd[0]}
net = Net().to(dev).to(memory_format=torch.channels_last).eval()
Xte, zte = prep("test")
Xtr, ztr = prep("train")
res = {}
for name, state in [(os.path.relpath(c, WS), s) for c, s in zip(ckpts, sd)] + [("SOUP", avg)]:
    net.load_state_dict(state)
    pt = predict(net, Xte)
    row = {"test_f1": f1_score(zte["label"], pt.argmax(1), average="macro")}
    if a["fold"] != "full":
        vi = np.where(np.array([USERS.index(u) for u in ztr["user"]]) == int(a["fold"]))[0]
        pv = predict(net, Xtr[torch.from_numpy(vi).to(dev)])
        row["val_f1"] = f1_score(ztr["label"][vi], pv.argmax(1), average="macro")
    row["test_running_f1"] = f1_score(zte["label"], pt.argmax(1), average=None, labels=range(5))[1]
    res[name] = row
    print(f"{name:45s} " + "  ".join(f"{k} {v:.4f}" for k, v in row.items()), flush=True)
nparams = sum(p.numel() for p in net.parameters())
print(f"soup params {nparams:,} (one model)")
