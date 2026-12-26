#!/usr/bin/env python3
"""KL divergence and top-token agreement between two logit files (rows of n_vocab float32).

    kld.py ours.bin reference.bin n_vocab [start:end ...]

Rows are read a few at a time, so large vocabularies and long texts fit in memory.
Optional ranges (row indices, end exclusive) print the same figures for parts of the text.
"""
import sys
import numpy as np

a = np.memmap(sys.argv[1], dtype=np.float32, mode="r")
r = np.memmap(sys.argv[2], dtype=np.float32, mode="r")
n_vocab = int(sys.argv[3])
assert a.size == r.size, f"sizes differ: {a.size} vs {r.size}"
a = a.reshape(-1, n_vocab)
r = r.reshape(-1, n_vocab)
rows = a.shape[0]


def logsoftmax(x):
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


kld = np.zeros(rows)
top1 = np.zeros(rows, dtype=bool)
dp = np.zeros(rows)
step = 16
for i in range(0, rows, step):
    x = a[i : i + step].astype(np.float64)
    y = r[i : i + step].astype(np.float64)
    lx, ly = logsoftmax(x), logsoftmax(y)
    py = np.exp(ly)
    kld[i : i + step] = (py * (ly - lx)).sum(axis=1)
    top1[i : i + step] = x.argmax(1) == y.argmax(1)
    dp[i : i + step] = np.abs(np.exp(lx) - py).max(axis=1)


def report(label, s):
    print(
        f"{label}mean KLD {kld[s].mean():.5f}  max KLD {kld[s].max():.5f}  "
        f"top-1 agreement {top1[s].mean() * 100:.1f}%  max |dp| {dp[s].max():.4f}"
    )


report("", slice(0, rows))
for spec in sys.argv[4:]:
    lo, hi = (int(v) if v else None for v in spec.split(":"))
    report(f"rows {spec}: ", slice(lo, hi))
