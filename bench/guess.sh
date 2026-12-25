#!/bin/bash
# Measures guessing ahead (speculative decoding from earlier text): each prompt in
# bench/guess_prompts.tsv is generated with --draft 0 and --draft 8 in turn, greedy, and the
# medians are printed. Also checks that both give the same text.
#
#   bench/guess.sh model.gguf [runs] [threads]
set -euo pipefail
model=$1; runs=${2:-5}; threads=${3:-$(nproc)}
here=$(cd "$(dirname "$0")" && pwd)
bin=${TUBALI:-$here/../target/release/tubali}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
: > "$tmp/runs"
while IFS=$'\t' read -r name prompt; do
  p=$(printf '%b' "$prompt")
  for _ in $(seq "$runs"); do
    for d in 0 8; do
      "$bin" run "$model" -p "$p" -n 160 --temp 0 -t "$threads" --draft "$d" > "$tmp/out_$d" 2> "$tmp/err"
      speed=$(grep -o 'generated [0-9]* tokens at [0-9.]*' "$tmp/err" | awk '{print $5}')
      kept=$(grep -o 'kept [0-9]* ([0-9]*%)' "$tmp/err" | grep -o '([0-9]*' | tr -d '(' || true)
      steps=$(grep -o '[0-9]* model steps' "$tmp/err" | awk '{print $1}' || true)
      echo "$name $d $speed ${kept:--} ${steps:--}" >> "$tmp/runs"
    done
  done
  cmp -s "$tmp/out_0" "$tmp/out_8" || echo "$name: the text differs with guessing on" >&2
done < "$here/guess_prompts.tsv"
python3 - "$tmp/runs" <<'PY'
import collections, statistics as st, sys
speed, kept, steps, names = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list), []
for line in open(sys.argv[1]):
    n, d, s, k, m = line.split()
    if n not in names: names.append(n)
    speed[n, d].append(float(s))
    if k != '-': kept[n].append(int(k)); steps[n].append(int(m))
print(f"{'prompt':8s} {'off':>6s} {'on':>6s} {'gain':>7s} {'kept':>5s} {'steps':>6s}")
for n in names:
    a, b = st.median(speed[n, '0']), st.median(speed[n, '8'])
    k = f"{st.median(kept[n]):.0f}%" if kept[n] else '-'
    m = f"{st.median(steps[n]):.0f}" if steps[n] else '160'
    print(f"{n:8s} {a:6.1f} {b:6.1f} {100 * (b / a - 1):+6.1f}% {k:>5s} {m:>6s}")
PY
