#!/usr/bin/env python3
"""A database client for the co-tenant benchmark: random primary-key lookups on SQLite.

SQLite's own cache is kept small, so like most databases on a small server it relies on
the operating system's page cache; when that cache is taken by something else, lookups
go to disk and get slower. Writes one JSON line per second and a summary at the end.

  dbload.py DB SECONDS OUT.json
"""
import json
import math
import os
import random
import sqlite3
import sys
import time
from array import array

path, seconds, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
db.execute("PRAGMA cache_size=-2048")  # 2 MiB of SQLite cache
db.execute("PRAGMA mmap_size=0")
n = db.execute("SELECT max(id) FROM kv").fetchone()[0] + 1
q = "SELECT val FROM kv WHERE id=?"


def read_bytes():
    for line in open("/proc/self/io"):
        if line.startswith("read_bytes:"):
            return int(line.split()[1])
    return 0


# warm the page cache with the whole table, as a busy database would have it
t = time.time()
for _ in db.execute("SELECT length(val) FROM kv"):
    pass
warm_s = time.time() - t

rng = random.Random(1)
# latency histograms per second, 8 buckets per doubling (about 9% resolution)
NB = 8 * 34
hist = []
start_wall = time.time()
start = time.perf_counter()
end = start + seconds
rb0 = read_bytes()
log2 = math.log2
while True:
    now = time.perf_counter()
    if now >= end:
        break
    sec = int(now - start)
    while len(hist) <= sec:
        hist.append(array("L", bytes(8 * NB)))
    k = rng.randrange(n)
    t0 = time.perf_counter_ns()
    db.execute(q, (k,)).fetchone()
    ns = time.perf_counter_ns() - t0
    hist[sec][min(NB - 1, int(log2(max(ns, 1)) * 8))] += 1
json.dump(
    {"warm_s": warm_s, "start_wall": start_wall, "hist": [list(h) for h in hist], "disk_read_bytes": read_bytes() - rb0},
    open(out, "w"),
)
