"""One-off preprocessing (Karel summary, section 3).

Raw window: (480, 232) float16; 56 or 232 valid columns from column 0, rest zero padding;
up to ~15 missing steps at the end (zero rows).
The valid columns are 4 antenna links side by side (4 x 14 or 4 x 58 subcarriers).
Each link is resampled separately to 16 bins -> 4 x 16 = 64 columns.

Output cache (data/cache/{train,test}.npz):
  x      (N, 480, 64) float16  resampled amplitude, NOT normalised (normalisation is done on GPU
                               at train time so variants can be compared)
  ncols  (N,) int16            56 or 232 (device type)
  tvalid (N,) int16            number of valid time steps
"""
import os, sys, numpy as np, pandas as pd, torch, torch.nn.functional as F

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BINS = 16


def load_split(split, csv):
    df = pd.read_csv(os.path.join(WS, "data", csv))
    X = np.stack([np.load(os.path.join(WS, "data", split, f)) for f in df.filename])
    return df, X  # (N, 480, 232) float16


def resample(X):
    N, T, C = X.shape
    nonzero_col = (X != 0).any(axis=1)                      # (N, 232)
    ncols = np.where(nonzero_col[:, 56:].any(axis=1), 232, 56).astype(np.int16)
    # sanity: valid columns are exactly the first ncols
    for n in (56, 232):
        sel = ncols == n
        assert not nonzero_col[sel][:, n:].any(), "non-zero data beyond the valid columns"
    nonzero_row = (X != 0).any(axis=2)                      # (N, 480)
    tvalid = (T - np.argmax(nonzero_row[:, ::-1], axis=1)).astype(np.int16)
    out = np.zeros((N, T, 4 * BINS), np.float16)
    for n in (56, 232):
        idx = np.where(ncols == n)[0]
        S = n // 4
        for s in range(0, len(idx), 512):
            b = idx[s:s + 512]
            x = torch.from_numpy(X[b, :, :n].astype(np.float32)).view(len(b), T, 4, S)
            x = x.permute(0, 2, 1, 3)                       # (B, 4 links, T, S)
            # antialias matters for 58 -> 16 (downsampling); 14 -> 16 is a plain linear upsample
            x = F.interpolate(x, size=(T, BINS), mode="bilinear", align_corners=True, antialias=True)
            out[b] = x.permute(0, 2, 1, 3).reshape(len(b), T, 4 * BINS).numpy().astype(np.float16)
    # padding rows stay exactly zero
    for i in range(N):
        out[i, tvalid[i]:] = 0
    return out, ncols, tvalid


def main():
    os.makedirs(os.path.join(WS, "data", "cache"), exist_ok=True)
    for split, csv in (("train", "labeled.csv"), ("test", "val.csv")):
        df, X = load_split(split, csv)
        x, ncols, tvalid = resample(X)
        np.savez(os.path.join(WS, "data", "cache", f"{split}.npz"), x=x, ncols=ncols, tvalid=tvalid,
                 filename=df.filename.values, label=df.label.values.astype(np.int64),
                 user=df.user_group.values if "user_group" in df else np.array([""] * len(df)))
        print(split, x.shape, "56-col share %.3f" % (ncols == 56).mean(),
              "tvalid min %d" % tvalid.min(), "short windows %d" % (tvalid < 480).sum())


if __name__ == "__main__":
    main()
