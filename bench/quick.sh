#!/usr/bin/env bash
# Measure what Tubali does on this server, in a few minutes, with one command:
#
#   curl -fsSL https://raw.githubusercontent.com/mudbase/tubali/main/bench/quick.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/mudbase/tubali/main/bench/quick.sh | bash -s -- --model qwen3-30b
#
# Options:
#   --model granite | qwen3-30b | /path/to/model.gguf | https://.../model.gguf   (default: granite)
#   --dir DIR        where to put the binary, the model and the results (default: ./tubali-bench)
#   --threads N      threads to use (default: all cores)
#   --no-serve       skip the test with several requests at once
#
# It downloads the latest Tubali release and the model (granite: 0.8 GB, qwen3-30b: 18.6 GB),
# then prints the machine, the disk's read speed and generation speed with the whole model in
# memory, with less memory, with fewer cores, and with several requests at once.
# Nothing is installed outside --dir and nothing is sent anywhere.
set -euo pipefail

MODEL=granite
DIR=./tubali-bench
THREADS=$(nproc)
SERVE=1
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --dir) DIR="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --no-serve) SERVE=0; shift ;;
    -h|--help) sed -n '2,17p' "$0" 2>/dev/null || true; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

say() { printf '%s\n' "$*" | tee -a "$RESULTS"; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "this script needs $1" >&2; exit 1; }; }
need curl; need tar; need awk; need xargs

if [ "$(uname -s)" != Linux ]; then
  echo "Tubali's prebuilt binaries are for Linux (x86-64 and ARM64); this is $(uname -s) $(uname -m)." >&2
  exit 1
fi

mkdir -p "$DIR"
DIR=$(cd "$DIR" && pwd)
RESULTS="$DIR/results.txt"
: > "$RESULTS"

# --- the machine -----------------------------------------------------------------------
cpu=$(awk -F: '/model name/ {sub(/^ +/, "", $2); print $2; exit}' /proc/cpuinfo)
# ARM boards (Raspberry Pi, Graviton, Ampere) have no "model name" line; lscpu knows the core
[ -n "$cpu" ] || cpu=$( (lscpu 2>/dev/null || true) | awk -F: '/^Model name/ {sub(/^ +/, "", $2); print $2; exit}')
if [ -r /proc/device-tree/model ]; then
  board=$(tr -d '\0' < /proc/device-tree/model)
  [ -n "$board" ] && cpu="$board, $cpu"
fi
feats=$( (grep -o -wE 'avx2|avx512f|avx512bw|avx512_vnni|amx_int8|asimddp|i8mm|sve|sve2' /proc/cpuinfo || true) | sort -u | tr '\n' ' ')
mem_total=$(awk '/MemTotal/ {printf "%.1f", $2 / 1048576}' /proc/meminfo)
mem_avail_mib=$(awk '/MemAvailable/ {printf "%d", $2 / 1024}' /proc/meminfo)
disk_free=$(df -h "$DIR" | awk 'NR == 2 {print $4}')
say "== Tubali quick benchmark, $(date -u '+%Y-%m-%d %H:%M UTC')"
say "CPU:    $cpu, $(nproc) cores ($feats)"
say "Memory: $mem_total GiB, $((mem_avail_mib / 1024)) GiB available"
say "Disk:   $disk_free free in $DIR"
ARCH=$(uname -m)
case "$ARCH" in
  x86_64) case " $feats " in *" avx2 "*) ;; *) say "Note: this CPU has no AVX2, so Tubali will be slow here." ;; esac ;;
  aarch64|arm64) ARCH=aarch64 ;;
  *) echo "Tubali has builds for x86-64 and ARM64 Linux, not $ARCH" >&2; exit 1 ;;
esac

# --- Tubali ----------------------------------------------------------------------------
if [ -n "${TUBALI_BIN:-}" ]; then
  BIN="$TUBALI_BIN"
else
  BIN="$DIR/tubali/tubali"
  if [ ! -x "$BIN" ]; then
    echo "downloading Tubali..."
    url=https://github.com/mudbase/tubali/releases/latest/download/tubali-$ARCH-linux.tar.gz
    curl -fsSL "$url" -o "$DIR/tubali.tar.gz"
    if command -v sha256sum >/dev/null && curl -fsSL "$url.sha256" -o "$DIR/tubali.sha256" 2>/dev/null; then
      (cd "$DIR" && awk '{print $1 "  tubali.tar.gz"}' tubali.sha256 | sha256sum -c --quiet -) || { echo "checksum mismatch" >&2; exit 1; }
    fi
    tar -C "$DIR" -xzf "$DIR/tubali.tar.gz"
  fi
fi
say "Tubali: $("$BIN" --version)"

# --- the model -------------------------------------------------------------------------
case "$MODEL" in
  granite) url=https://huggingface.co/bartowski/granite-3.1-1b-a400m-instruct-GGUF/resolve/main/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf ;;
  qwen3-30b) url=https://huggingface.co/bartowski/Qwen_Qwen3-30B-A3B-GGUF/resolve/main/Qwen_Qwen3-30B-A3B-Q4_K_M.gguf ;;
  http://*|https://*) url="$MODEL" ;;
  *) url="" ;;
esac
if [ -n "$url" ]; then
  MODEL_PATH="$DIR/$(basename "${url%%\?*}")"
  if [ ! -s "$MODEL_PATH" ] || [ -e "$MODEL_PATH.part" ]; then
    echo "downloading $(basename "$MODEL_PATH") (resumes if interrupted)..."
    touch "$MODEL_PATH.part"
    curl -fL -C - --retry 5 -o "$MODEL_PATH" "$url"
    rm -f "$MODEL_PATH.part"
  fi
else
  MODEL_PATH="$MODEL"
  [ -s "$MODEL_PATH" ] || { echo "no model file at $MODEL_PATH" >&2; exit 1; }
fi
model_mib=$(( $(stat -c %s "$MODEL_PATH") / 1048576 ))
say "Model:  $(basename "$MODEL_PATH"), $model_mib MiB"

# --- the disk --------------------------------------------------------------------------
# Sequential direct reads of up to 1 GiB of the model file: how fast experts can come off disk.
disk=$(dd if="$MODEL_PATH" of=/dev/null bs=4M count=256 iflag=direct 2>&1 | awk -F', ' '/copied/ {print $NF}' || true)
say "Disk read speed: ${disk:-unknown}"
say ""

# --- generation speed ------------------------------------------------------------------
# Each run reads a 64-token prompt and generates 64 tokens, feeding random tokens like llama-bench.
run() { # label, then tubali bench arguments
  local label="$1"; shift
  local out line
  out=$("$BIN" bench "$MODEL_PATH" --prompt-len 64 --gen 64 --runs 1 --ctx 256 "$@" 2>&1) || {
    say "$(printf '%-34s failed: %s' "$label" "$(printf '%s' "$out" | tail -1)")"; return; }
  line=$(printf '%s\n' "$out" | awk '/^run 1:/ {sub(/^run 1: /, ""); sub(/ \([0-9]+ tokens\)/, ""); print}')
  say "$(printf '%-34s %s' "$label" "$line")"
}

fits=0
[ $((model_mib + 1024)) -lt "$mem_avail_mib" ] && fits=1
say "Speed, one request at a time:"
if [ $fits = 1 ]; then
  run "all in memory, $THREADS threads" --mode ram -t "$THREADS"
  [ "$THREADS" -ge 4 ] && run "all in memory, $((THREADS / 2)) threads" --mode ram -t $((THREADS / 2))
  run "all in memory, 1 thread" --mode ram -t 1
  budgets="$((model_mib / 2)) $((model_mib / 4))"
else
  say "(the model does not fit in available memory, so every run streams experts from disk)"
  budgets="$((mem_avail_mib * 3 / 4)) $((model_mib / 4))"
fi
for b in $budgets; do
  [ "$b" -ge 128 ] && run "in ${b} MiB of memory, $THREADS threads" --budget "${b}M" -t "$THREADS"
done

# --- several requests at once ----------------------------------------------------------
if [ $SERVE = 1 ]; then
  say ""
  say "Several requests at once (64 tokens each, $THREADS threads):"
  port=$(( 20000 + RANDOM % 20000 ))
  budget=$(( fits == 1 ? model_mib + 1536 : mem_avail_mib * 3 / 4 ))
  cat > "$DIR/server.toml" <<EOF
[server]
listen = "127.0.0.1:$port"
model = "$MODEL_PATH"
model_name = "bench"
max_running = 16
max_context = 512
[engine]
threads = $THREADS
budget = "${budget}M"
kv_tokens = 8192
EOF
  "$BIN" serve --config "$DIR/server.toml" > "$DIR/server.log" 2>&1 &
  server=$!
  trap 'kill $server 2>/dev/null || true' EXIT
  for _ in $(seq 1 300); do
    curl -fs "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break
    kill -0 $server 2>/dev/null || { say "server did not start: $(tail -1 "$DIR/server.log")"; exit 1; }
    sleep 1
  done
  for n in 1 4 16; do
    start=$(date +%s.%N)
    seq 1 $n | xargs -P $n -I{} curl -fs "http://127.0.0.1:$port/v1/completions" -H 'Content-Type: application/json' \
      -d '{"model":"bench","prompt":"Write a short note for a shop owner about keeping daily sales records. Note {}:","max_tokens":64,"temperature":0}' \
      > "$DIR/responses.txt" || true
    end=$(date +%s.%N)
    tokens=$( (grep -o '"completion_tokens":[0-9]*' "$DIR/responses.txt" || true) | awk -F: '{s += $2} END {print s + 0}')
    say "$(awk -v n=$n -v t="$tokens" -v a="$start" -v b="$end" 'BEGIN {w = b - a; printf "%2d at once: %6.1f tokens/s in total, %5.1f each", n, t / w, t / w / n}')"
  done
  kill $server 2>/dev/null || true
fi

say ""
echo "Saved to $RESULTS."
echo
echo "Please share it: copy everything from the '== Tubali quick benchmark' line down and post it at"
echo "  https://github.com/mudbase/tubali/discussions/9"
echo "Numbers from machines we have not seen (AMD EPYC and Ryzen, Graviton, Ampere, Raspberry Pi,"
echo "older Intel) are the most useful. Thank you."
