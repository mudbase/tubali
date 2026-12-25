#!/usr/bin/env bash
# Compare Tubali with llama.cpp on every test model: prompt (batched) and step-by-step logits,
# in RAM mode and in streaming mode with a cache far smaller than the experts.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
T=${TUBALI:-$HERE/../target/release/tubali}
# llama_logits: build tools/llama_logits.cpp against llama.cpp (see the comment at its top)
LL=${LLAMA_LOGITS:-llama_logits}
CMP="python3 $(dirname "$0")/compare.py"
DIR=${1:-models}
fail=0
for m in "$DIR"/t-*.gguf; do
  name=$(basename "$m" .gguf)
  case "$name" in *llama*|*mixtral*) IDS="1,15043,3186,29991,450,4996,17354,1701,29916,432,17204,975,278,17366,11203";;
                  *) IDS="9707,1879,0,11,1234,567,890,12,3456,7890,111,222,333,4444,555";; esac
  nv=$($T info "$m" 2>/dev/null | python3 -c "import sys,json; t=sys.stdin.read(); print(json.loads(t[:t.index('}')+1])['n_vocab'])")
  case "$name" in *f32) tol=1e-3;; *Q8_0) tol=3e-2;; *) tol=6e-2;; esac
  rm -f /tmp/ref_last.bin /tmp/ref_all.bin
  if ! $LL "$m" /tmp/ref_last.bin 2 "$IDS" >/tmp/ll_err.txt 2>&1 || ! $LL "$m" /tmp/ref_all.bin 2 "$IDS" all >/dev/null 2>&1; then
    echo "$name  llama.cpp could not run it: $(grep -i error /tmp/ll_err.txt | head -1)"; fail=1; continue
  fi
  r1=$($T logits "$m" --tokens "$IDS" --out /tmp/t_last.bin -t 2 --mode ram 2>&1 && $CMP /tmp/t_last.bin /tmp/ref_last.bin $nv $tol) || fail=1
  r2=$($T logits "$m" --tokens "$IDS" --out /tmp/t_all.bin -t 2 --all --mode ram 2>&1 && $CMP /tmp/t_all.bin /tmp/ref_all.bin $nv $tol) || fail=1
  line="$name  prompt: $r1 | stepwise: $r2"
  # batch invariance: the last position of the whole-prompt pass must equal, bit for bit,
  # the same position computed one token at a time
  if python3 -c "
import sys
a=open('/tmp/t_last.bin','rb').read(); b=open('/tmp/t_all.bin','rb').read()
sys.exit(0 if a == b[len(b)-len(a):] else 1)"; then line="$line | batch-invariant"; else line="$line | BATCH-DEPENDENT"; fail=1; fi
  if [[ "$name" != *llama-* && "$name" != *qwen2-* && "$name" != *qwen3-* ]]; then
    # streaming with only 6 expert slots must give bit-identical logits to RAM mode
    $T logits "$m" --tokens "$IDS" --out /tmp/t_stream.bin -t 2 --all --mode stream --cache-slots 6 --ctx 64 2>/tmp/stream_err.txt
    if cmp -s /tmp/t_stream.bin /tmp/t_all.bin; then line="$line | stream: identical"; else line="$line | stream: DIFFERENT $(tail -1 /tmp/stream_err.txt)"; fail=1; fi
  fi
  echo "$line"
done
exit $fail
