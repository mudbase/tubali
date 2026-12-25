#!/usr/bin/env bash
# Run llama.cpp and Tubali inside the same hard memory limit and report speed,
# peak memory and bytes read from disk.
#
#   bench/limit.sh MODEL LIMIT_MB [THREADS] [PROMPT] [GEN]
#
# What it changes on the machine it runs on (meant for a disposable test VM, as root):
#   * sets memory.limit_in_bytes of one test cgroup, /sys/fs/cgroup/memory/tbench (cgroup v1);
#   * empties the page cache (echo 3 > /proc/sys/vm/drop_caches) before each run, so every
#     engine starts cold;
#   * starts each engine inside that cgroup.
# The page cache counts against the limit, exactly as in a container, so a model
# mapped with mmap competes for the same memory as everything else.
set -u
MODEL=$1
LIMIT_MB=$2
THREADS=${3:-2}
PROMPT=${4:-64}
GEN=${5:-64}
LLAMA_BENCH=${LLAMA_BENCH:-llama-bench}
TUBALI=${TUBALI:-$(cd "$(dirname "$0")/.." && pwd)/target/release/tubali}
CG=/sys/fs/cgroup/memory/tbench
OUT=/tmp/limit_out.txt

setup() {
  mkdir -p $CG
  echo $((LIMIT_MB * 1024 * 1024)) > $CG/memory.limit_in_bytes
  echo 0 > $CG/memory.max_usage_in_bytes
  sync
  echo 3 > /proc/sys/vm/drop_caches
}

# Runs "$@" inside the cgroup; leaves peak MiB, MiB read from disk and wall seconds in /tmp/limit_meta.json.
run_in_cg() {
  python3 - "$CG" "$OUT" "$@" <<'EOF'
import json, os, subprocess, sys, time
cg, out, cmd = sys.argv[1], sys.argv[2], sys.argv[3:]
def reads():
    for l in open('/proc/diskstats'):
        f = l.split()
        if f[2] == 'vda':
            return int(f[5]) * 512
    return 0
r0, t0 = reads(), time.time()
def enter():
    with open(os.path.join(cg, 'cgroup.procs'), 'w') as f:
        f.write(str(os.getpid()))
with open(out, 'w') as o:
    status = subprocess.call(cmd, stdout=o, stderr=subprocess.STDOUT, preexec_fn=enter)
meta = {
    'status': status,
    'peak_mib': int(open(os.path.join(cg, 'memory.max_usage_in_bytes')).read()) // 2**20,
    'read_mib': (reads() - r0) // 2**20,
    'wall_s': time.time() - t0,
}
json.dump(meta, open('/tmp/limit_meta.json', 'w'))
sys.exit(status)
EOF
}

report() {
  python3 - "$1" <<'EOF'
import json, sys
label = sys.argv[1]
m = json.load(open('/tmp/limit_meta.json'))
txt = open('/tmp/limit_out.txt').read()
if m['status'] != 0:
    lines = txt.strip().splitlines()
    errs = [l for l in lines if 'error' in l.lower() or 'failed' in l.lower()]
    if m['status'] in (-9, 137):
        why = 'killed for running out of memory'
    elif errs:
        why = errs[0].strip()[:140]
    else:
        why = (lines[-1][:120] if lines else f"exit {m['status']}")
    print(f"  {label:<28} FAILED: {why} (peak {m['peak_mib']} MiB)")
    sys.exit()
if label.startswith('llama'):
    d = json.loads(txt[txt.index('['):txt.rindex(']') + 1])
    pp = [x for x in d if x['n_prompt'] > 0][0]['avg_ts']
    tg = [x for x in d if x['n_gen'] > 0][0]['avg_ts']
    extra = ''
else:
    d = json.loads(txt.strip().splitlines()[-1])
    pp = d['prefill_tps'][0]
    tg = d['decode_tps'][0]
    c = d.get('cache')
    extra = f"mode {d['plan']['mode']}" + (f", cache hit {c['hit_rate']*100:.1f}%" if c else '')
    rt = d.get('routing')
    if rt:
        extra += f", {rt['mean_experts_used']:.0f} of {rt['experts_per_layer']} experts used per layer"
print(f"  {label:<28} prompt {pp:7.1f} tok/s  generate {tg:6.2f} tok/s  peak {m['peak_mib']:>5} MiB  read {m['read_mib']:>6} MiB  {m['wall_s']:5.0f}s  {extra}")
EOF
}

ENGINES=${ENGINES:-llama,tubali}   # ENGINES=tubali skips llama.cpp
echo "model=$(basename $MODEL) limit=${LIMIT_MB}MiB threads=$THREADS prompt=$PROMPT gen=$GEN"
if [[ $ENGINES == *llama* ]]; then
setup; run_in_cg $LLAMA_BENCH -m $MODEL -t $THREADS -p $PROMPT -n $GEN -r 1 -o json ${LLAMA_BENCH_ARGS:-}; report "llama.cpp (mmap)"
setup; run_in_cg $LLAMA_BENCH -m $MODEL -t $THREADS -p $PROMPT -n $GEN -r 1 -o json --load-mode mmap --repack 0 ${LLAMA_BENCH_ARGS:-}; report "llama.cpp (mmap, no repack)"
setup; run_in_cg $LLAMA_BENCH -m $MODEL -t $THREADS -p $PROMPT -n $GEN -r 1 -o json --load-mode none ${LLAMA_BENCH_ARGS:-}; report "llama.cpp (no mmap)"
fi
BUDGET=$((LIMIT_MB - 16))
setup; run_in_cg $TUBALI bench $MODEL -t $THREADS --prompt-len $PROMPT --gen $GEN --runs 1 --json \
  --budget ${BUDGET}M --ctx $((PROMPT + GEN + 64)) ${TUBALI_ARGS:-}; report "tubali"
