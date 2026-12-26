#!/usr/bin/env bash
# Tubali against llama.cpp on whole models in memory: a 512-token prompt (Tubali at prompt
# batches 256 and 512) and 128 generated tokens, each engine run twice in turns, best run of
# each. A VM's speed moves with its host's load, so taking turns keeps the comparison fair.
#   bench/vs_llama.sh [-t THREADS] model.gguf...      (llama-bench on the PATH; BUDGET=5G by default)
set -eu
THREADS=2
if [[ "${1:-}" == "-t" ]]; then THREADS=$2; shift 2; fi
BUDGET=${BUDGET:-5G}
T=${TUBALI:-$(cd "$(dirname "$0")/.." && pwd)/target/release/tubali}
best() { python3 -c "import sys; print(max(float(x) for x in sys.argv[1:]))" "$@"; }
for f in "$@"; do
  p256=0; p512=0; tg=0; lpp=0; ltg=0
  for rep in 1 2; do
    for b in 256 512; do
      v=$($T bench "$f" --prompt-len 512 --gen 1 -t "$THREADS" --runs 2 --budget "$BUDGET" --batch $b --json 2>/dev/null | tail -1 |
        python3 -c "import sys,json; print(max(json.loads(sys.stdin.read())['prefill_tps']))")
      if [[ $b == 256 ]]; then p256=$(best $p256 $v); else p512=$(best $p512 $v); fi
    done
    v=$($T bench "$f" --prompt-len 8 --gen 128 -t "$THREADS" --runs 2 --budget "$BUDGET" --json 2>/dev/null | tail -1 |
      python3 -c "import sys,json; print(max(json.loads(sys.stdin.read())['decode_tps']))")
    tg=$(best $tg $v)
    read -r lp lt < <(llama-bench -m "$f" -t "$THREADS" -p 512 -n 128 -r 2 -o json 2>/dev/null | python3 -c "
import sys,json
r=json.load(sys.stdin)
print(max(x for e in r if e['n_prompt'] > 0 for x in e['samples_ts']), max(x for e in r if e['n_gen'] > 0 for x in e['samples_ts']))")
    lpp=$(best $lpp $lp); ltg=$(best $ltg $lt)
  done
  printf '%s  prompt: tubali %.1f (batch 256) %.1f (batch 512), llama.cpp %.1f | generation: tubali %.2f, llama.cpp %.2f\n' \
    "$(basename "$f" .gguf)" "$p256" "$p512" "$lpp" "$tg" "$ltg"
done
