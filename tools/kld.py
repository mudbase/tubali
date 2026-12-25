#!/usr/bin/env python3
"""KL divergence and top-token agreement between two logit files (rows of n_vocab float32)."""
import sys
import numpy as np

def logsoftmax(x):
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))

a = np.fromfile(sys.argv[1], dtype=np.float32).reshape(-1, int(sys.argv[3])).astype(np.float64)
r = np.fromfile(sys.argv[2], dtype=np.float32).reshape(-1, int(sys.argv[3])).astype(np.float64)
la, lr = logsoftmax(a), logsoftmax(r)
pr = np.exp(lr)
kld = (pr * (lr - la)).sum(axis=1)
top1 = (a.argmax(1) == r.argmax(1)).mean()
dp = np.abs(np.exp(la) - pr).max(axis=1)
print(f"mean KLD {kld.mean():.5f}  max KLD {kld.max():.5f}  top-1 agreement {top1*100:.1f}%  max |dp| {dp.max():.4f}")
