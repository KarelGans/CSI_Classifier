"""Compare runs on the test set: EMA steady level (mean of epochs 10-30) + best epochs. Usage: compare.py run [run ...]"""
import sys, numpy as np
from sklearn.metrics import f1_score
y = np.load('/home/user1/CSI_Classifier/data/cache/test.npz', allow_pickle=True)['label']
for run in sys.argv[1:]:
    z = np.load(f'/home/user1/CSI_Classifier/runs/{run}/probs.npz')
    f = lambda key: np.array([f1_score(y, p.astype(np.float32).argmax(1), average='macro') for p in z[key]])
    fe, fr = f('test_ema'), f('test_raw')
    rf = np.array([f1_score(y, p.astype(np.float32).argmax(1), average=None, labels=range(5))[1] for p in z['test_ema']])
    print(f"{run:22s} EMA best {fe.max():.4f} (ep {fe.argmax()+1:2d}) mean10-30 {fe[9:].mean():.4f} | raw best {fr.max():.4f} (ep {fr.argmax()+1:2d}) mean10-30 {fr[9:].mean():.4f} | running F1 EMA mean10-30 {rf[9:].mean():.3f}")
