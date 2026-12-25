#!/usr/bin/env python3
"""Compare two raw float32 logit files row by row (rows of n_vocab values)."""
import sys
import numpy as np

a = np.fromfile(sys.argv[1], dtype=np.float32)
b = np.fromfile(sys.argv[2], dtype=np.float32)
n_vocab = int(sys.argv[3])
assert a.size == b.size, f"sizes differ: {a.size} vs {b.size}"
a = a.reshape(-1, n_vocab)
b = b.reshape(-1, n_vocab)
worst = 0.0
top1 = 0
top10 = 0.0
for i in range(a.shape[0]):
    rel = np.linalg.norm(a[i] - b[i]) / (np.linalg.norm(b[i]) + 1e-12)
    worst = max(worst, rel)
    top1 += int(np.argmax(a[i]) == np.argmax(b[i]))
    ta = set(np.argsort(-a[i])[:10]); tb = set(np.argsort(-b[i])[:10])
    top10 += len(ta & tb) / 10
rows = a.shape[0]
print(f"rows={rows} worst_rel_l2={worst:.2e} top1_agree={top1}/{rows} top10_overlap={top10/rows:.3f}")
sys.exit(0 if worst < float(sys.argv[4] if len(sys.argv) > 4 else 1e-2) else 1)
