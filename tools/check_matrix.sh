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
  read -r nv ne < <($T info "$m" 2>/dev/null | python3 -c "import sys,json; c=json.JSONDecoder().raw_decode(sys.stdin.read())[0]; print(c['n_vocab'], c['n_expert'])")
  case "$name" in *f32) tol=1e-3;; *Q8_0) tol=3e-2;; *) tol=6e-2;; esac
  # llama.cpp looks GELU up in a table of f16 values; Tubali computes it in f32 unless
  # TUBALI_GELU_F16=1. Gemma 4 does not scale its attention scores, so a single f16 rounding
  # that goes the other way moves its logits by a few percent (llama.cpp's own two attention
  # paths differ that much on these models): compare it the way llama.cpp computes, with the
  # K-quant tolerance.
  GE=""
  case "$name" in *gemma4*) GE="TUBALI_GELU_F16=1"; [[ $name == *f32 ]] || tol=6e-2;; esac
  rm -f /tmp/ref_last.bin /tmp/ref_all.bin
  if ! $LL "$m" /tmp/ref_last.bin 2 "$IDS" >/tmp/ll_err.txt 2>&1 || ! $LL "$m" /tmp/ref_all.bin 2 "$IDS" all >/dev/null 2>&1; then
    echo "$name  llama.cpp could not run it: $(grep -i error /tmp/ll_err.txt | head -1)"; fail=1; continue
  fi
  r1=$(env $GE $T logits "$m" --tokens "$IDS" --out /tmp/t_last.bin -t 2 --mode ram 2>&1 && $CMP /tmp/t_last.bin /tmp/ref_last.bin $nv $tol) || { fail=1; r1="$r1 OVER $tol"; }
  r2=$(env $GE $T logits "$m" --tokens "$IDS" --out /tmp/t_all.bin -t 2 --all --mode ram 2>&1 && $CMP /tmp/t_all.bin /tmp/ref_all.bin $nv $tol) || { fail=1; r2="$r2 OVER $tol"; }
  line="$name  prompt: $r1 | stepwise: $r2"
  # batch invariance: the last position of the whole-prompt pass must equal, bit for bit,
  # the same position computed one token at a time
  if python3 -c "
import sys
a=open('/tmp/t_last.bin','rb').read(); b=open('/tmp/t_all.bin','rb').read()
sys.exit(0 if a == b[len(b)-len(a):] else 1)"; then line="$line | batch-invariant"; else line="$line | BATCH-DEPENDENT"; fail=1; fi
  # the same with 48 tokens, so the prompt runs through the large-batch kernels (AMX on Xeons)
  LONG=$(python3 -c "print(','.join(str((i * 7919) % ($nv - 10) + 5) for i in range(48)))")
  env $GE $T logits "$m" --tokens "$LONG" --out /tmp/t_llast.bin -t 2 --mode ram 2>/dev/null
  env $GE $T logits "$m" --tokens "$LONG" --out /tmp/t_lall.bin -t 2 --all --mode ram 2>/dev/null
  if python3 -c "
import sys
a=open('/tmp/t_llast.bin','rb').read(); b=open('/tmp/t_lall.bin','rb').read()
sys.exit(0 if len(a) > 0 and a == b[len(b)-len(a):] else 1)"; then line="$line | long batch-invariant"; else line="$line | LONG BATCH-DEPENDENT"; fail=1; fi
  if [[ "$ne" != "0" ]]; then
    # streaming with only 6 expert slots must give bit-identical logits to RAM mode
    env $GE $T logits "$m" --tokens "$IDS" --out /tmp/t_stream.bin -t 2 --all --mode stream --cache-slots 6 --ctx 64 2>/tmp/stream_err.txt
    if cmp -s /tmp/t_stream.bin /tmp/t_all.bin; then line="$line | stream: identical"; else line="$line | stream: DIFFERENT $(tail -1 /tmp/stream_err.txt)"; fail=1; fi
  fi
  echo "$line"
done
exit $fail
