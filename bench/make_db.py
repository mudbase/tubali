#!/usr/bin/env python3
"""Make the SQLite database for bench/cotenant.sh: 1,000,000 rows of 480 bytes (about 490 MB).

  bench/make_db.py [bench/kv.sqlite]
"""
import os
import sqlite3
import sys

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "kv.sqlite")
if os.path.exists(path):
    os.remove(path)
db = sqlite3.connect(path)
db.execute("PRAGMA journal_mode=OFF")
db.execute("PRAGMA synchronous=OFF")
db.execute("PRAGMA page_size=4096")
db.execute("CREATE TABLE kv(id INTEGER PRIMARY KEY, val BLOB)")
blob = os.urandom(480 * 1000)
db.executemany("INSERT INTO kv VALUES (?,?)", ((i, blob[(i * 7919) % 1000 * 480:][:480]) for i in range(1_000_000)))
db.commit()
db.close()
print(f"{path}: {os.path.getsize(path) / 2**20:.0f} MiB")
