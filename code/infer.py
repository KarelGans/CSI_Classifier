"""Inference: fill a submission CSV (filename,label) with predictions of one checkpoint.

  python code/infer.py --ckpt runs/r10c/fold0_s0/best_test.pt --csv infer_test_sub.csv

Reads the raw .npy windows from data/test/ in the CSV's order, applies the same preprocessing as
training (4 links x 16 bins, dynamic normalisation), runs the model with the same 4 test-time views
(identity, time flip, subcarrier flip, both) and writes the arg-max class into the label column.
Settings are taken from the checkpoint's args.json. The CSV is rewritten in place (same header/order).
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch, torch.nn.functional as F, timm

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "code"))
from preprocess import resample          # same resampling code that built the training cache

T, L, S = 480, 4, 16
p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--csv", required=True, help="submission file to fill (filename,label)")
p.add_argument("--data_dir", default=os.path.join(WS, "data", "test"))
args = p.parse_args()

a = {"lp_fixed": 0, "preemph": 0, **json.load(open(os.path.join(os.path.dirname(args.ckpt), "args.json")))}
assert a["norm"] == "dynamic_window" and a["lp_fixed"] == 0 and a["preemph"] == 0, "infer.py implements the r10c preprocessing only"
dev = torch.device("cuda")

# ---- data: raw windows in the CSV's order
sub = pd.read_csv(args.csv)
X = np.stack([np.load(os.path.join(args.data_dir, f)) for f in sub.filename])        # (N, 480, 232) float16
x64, ncols, tvalid = resample(X)                                                      # (N, 480, 64)
x = torch.from_numpy(x64.astype(np.float32)).to(dev)
tv = torch.from_numpy(tvalid.astype(np.int64)).to(dev)
m = (torch.arange(T, device=dev)[None, :] < tv[:, None]).float()[..., None]
n = tv.float()[:, None, None]
x = (x - (x * m).sum(1, keepdim=True) / n) * m                                        # remove static part
x = x / (((x ** 2).sum((1, 2), keepdim=True) / (n * x.shape[2])).sqrt() + 1e-6)      # window RMS = 1


# ---- model
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = timm.create_model(a["backbone"], pretrained=False, num_classes=5, in_chans=1)

    def forward(self, x):
        B = x.shape[0]
        x = x.view(B, T, L, S).permute(0, 2, 1, 3)
        x = F.interpolate(x, size=(T, a["width"] // L), mode="bilinear", align_corners=False)
        x = x.permute(0, 2, 1, 3).reshape(B, T, a["width"])
        return self.m(x[:, None].contiguous(memory_format=torch.channels_last))


net = Net().to(dev).to(memory_format=torch.channels_last).eval()
net.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
nparams = sum(q.numel() for q in net.parameters())
assert nparams <= 15_000_000


def view(z, v):
    if v in ("tf", "tsf"):
        z = z.flip(1)
    if v in ("sf", "tsf"):
        z = z.flip(2)
    return z


probs = []
with torch.no_grad():
    for s in range(0, len(x), 256):
        xb, pr = x[s:s + 256], 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for v in ("id", "tf", "sf", "tsf"):
                pr = pr + net(view(xb, v)).float().softmax(1)
        probs.append(pr / 4)
probs = torch.cat(probs).cpu().numpy()
sub["label"] = probs.argmax(1).astype(int)
sub.to_csv(args.csv, index=False)
np.save(os.path.splitext(args.csv)[0] + "_probs.npy", probs)
print(f"model {args.ckpt} ({nparams:,} params) -> wrote {len(sub)} predictions to {args.csv}")
print("predicted class counts:", dict(zip(["jumping", "running", "seated", "walking", "waving"],
                                        np.bincount(sub.label, minlength=5).tolist())))
