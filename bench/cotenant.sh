#!/usr/bin/env bash
# A database and an AI engine on one machine with a hard memory limit (like a small VPS
# or a container). Measures how much each engine slows the database's lookups.
#
#   bench/cotenant.sh MODEL LIMIT_MB TUBALI_BUDGET_MB
#
# What it changes on the machine it runs on (meant for a disposable test VM, as root):
#   * sets memory.limit_in_bytes of the test cgroup /sys/fs/cgroup/memory/tbench;
#   * empties the page cache before each scenario;
#   * runs the database client and the engine inside that cgroup, each on its own CPU,
#     so only memory and disk are shared.
set -u
MODEL=$1
LIMIT_MB=$2
BUDGET_MB=$3
DB=${DB:-$(cd "$(dirname "$0")" && pwd)/kv.sqlite}   # make it with bench/make_db.py
LLAMA_BENCH=${LLAMA_BENCH:-llama-bench}
TUBALI=${TUBALI:-$(cd "$(dirname "$0")/.." && pwd)/target/release/tubali}
HERE=$(cd "$(dirname "$0")" && pwd)
CG=/sys/fs/cgroup/memory/tbench
DUR=${DUR:-60}
GEN=${GEN:-160}

setup() {
  mkdir -p $CG
  echo $((LIMIT_MB * 1024 * 1024)) > $CG/memory.limit_in_bytes
  sync
  echo 3 > /proc/sys/vm/drop_caches
  echo 0 > $CG/memory.max_usage_in_bytes
}

# in_cg CPU CMD...: run CMD on CPU inside the cgroup
in_cg() {
  local cpu=$1; shift
  python3 -c '
import os, sys
with open(sys.argv[1] + "/cgroup.procs", "w") as f: f.write(str(os.getpid()))
os.sched_setaffinity(0, {int(sys.argv[2])})
os.execvp(sys.argv[3], sys.argv[3:])' "$CG" "$cpu" "$@"
}

scenario() {
  local label=$1; shift
  setup
  in_cg 0 python3 "$HERE/dbload.py" "$DB" $DUR /tmp/db_$$.json &
  local dbpid=$!
  sleep 6  # warm-up (about 2s) and a quiet baseline window
  local t0=$(date +%s.%N)
  local status=0
  : > /tmp/ai_$$.txt
  if [ $# -gt 0 ]; then
    in_cg 1 "$@" > /tmp/ai_$$.txt 2>&1 || status=$?
  fi
  local t1=$(date +%s.%N)
  wait $dbpid
  python3 - "$label" /tmp/db_$$.json /tmp/ai_$$.txt $status "$t0" "$t1" $CG <<'PY'
import json, sys
label, dbf, aif, status, t0, t1, cg = sys.argv[1:8]
d = json.load(open(dbf))
hist = d["hist"]
NB = len(hist[0]) if hist else 0
# the engine ran from t0 to t1 (wall clock); without one, use the whole run after 2s
if float(t1) - float(t0) > 1:
    a, b = float(t0) - d["start_wall"], float(t1) - d["start_wall"]
else:
    a, b = 2.0, float(len(hist))
a, b = int(a + 0.999), min(int(b), len(hist))
merged = [0] * NB
for sec in range(a, b):
    for i, c in enumerate(hist[sec]):
        merged[i] += c
total = sum(merged)
def p(q):
    want, run = q * total, 0
    for i, c in enumerate(merged):
        run += c
        if run >= want and c:
            return 2 ** ((i + 1) / 8) / 1000  # bucket top, in microseconds
    return float("nan")
qps = total / max(b - a, 1)
peak = int(open(cg + "/memory.max_usage_in_bytes").read()) // 2**20
ai = ""
txt = open(aif).read() if aif and int(status) == 0 else ""
if int(status) != 0:
    ai = "engine FAILED (" + ("killed: out of memory" if int(status) in (137, -9) else f"exit {status}") + ")"
elif "tg" in txt or "avg_ts" in txt:
    try:
        j = json.loads(txt[txt.index("["):txt.rindex("]") + 1])
        ai = f"engine {[x for x in j if x['n_gen'] > 0][0]['avg_ts']:.1f} tok/s"
    except Exception:
        ai = "engine ran"
elif txt.strip():
    try:
        j = json.loads(txt.strip().splitlines()[-1])
        ai = f"engine {j['decode_tps'][0]:.1f} tok/s ({j['plan']['mode']})"
    except Exception:
        ai = "engine ran"
print(f"  {label:<28} db p50 {p(.5):6.0f} us  p99 {p(.99):7.0f} us  p99.9 {p(.999):7.0f} us  {qps:7.0f} q/s  "
      f"db disk reads {d['disk_read_bytes']/2**20:6.0f} MiB  peak {peak} MiB  {ai}")
PY
}

echo "limit ${LIMIT_MB} MiB, database $(du -m $DB | cut -f1) MiB, model $(du -m $MODEL | cut -f1) MiB"
scenario "database alone"
scenario "+ llama.cpp (mmap)" $LLAMA_BENCH -m $MODEL -t 1 -p 0 -n $GEN -r 1 -o json --no-warmup
scenario "+ llama.cpp (mmap, no repack)" $LLAMA_BENCH -m $MODEL -t 1 -p 0 -n $GEN -r 1 -o json --no-warmup --load-mode mmap --repack 0
scenario "+ tubali (${BUDGET_MB} MiB budget)" $TUBALI bench $MODEL -t 1 --prompt-len 8 --gen $GEN --runs 1 --json --budget ${BUDGET_MB}M --ctx $((GEN + 64))
