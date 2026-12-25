# Benchmarks

All numbers below were measured on 25 December 2026.

**Machine:** a cloud VM with 2 vCPUs (Intel Xeon, AVX-512 with VNNI), 7.8 GB of RAM and a virtual NVMe disk reading about 2.3 GB/s (0.44 ms per random 1 MiB read). Its two cores share hardware with other tenants, so two-thread numbers vary from run to run; single-thread numbers are steadier.

**Model:** IBM Granite 3.1 1B-A400M Instruct, Q4_K_M (784 MiB file: 85 MiB always used, 698 MiB of experts; 32 experts per layer, 8 used per token).

**llama.cpp:** built from source the same day with native CPU flags. "mmap" is its default; "no repack" turns off its repacked weight copies (`--repack 0`); "no mmap" reads the model into memory (`--load-mode none`).

## Inside a memory limit

`bench/limit.sh MODEL LIMIT_MB 2 64 64`: each engine alone in a cgroup memory limit, page cache emptied before each run, 64-token prompt, 64 generated tokens, 2 threads. Tubali gets the limit minus 16 MiB as its budget.

| Limit | llama.cpp (mmap) | llama.cpp (no repack) | llama.cpp (no mmap) | Tubali | Tubali expert cache hits |
|---|---|---|---|---|---|
| 1200 MiB | 38.6 tok/s | 36.4 | 42.0 | 32.9 (all in RAM) | |
| 600 MiB | killed | 14.4 | killed | 15.8 | 91% |
| 400 MiB | killed | 5.1 | killed | 11.4 | 72% |
| 300 MiB | killed | 2.9 | killed | 10.0 | 31% |
| 200 MiB | killed | 2.5 | killed | 9.4 | 3% |
| 170 MiB | killed | 2.6 | killed | 10.8 | 2% |

Generation speed in tokens per second. "Killed" means the kernel's out-of-memory killer stopped it. Disk reads at 300 MiB: llama.cpp 26.0 GiB, Tubali 12.7 GiB. Below about 300 MiB Tubali's cache holds almost nothing and its speed is set by the disk: each token needs about 175 MiB of experts, and prediction keeps the reads overlapped with computing.

## Next to a database

`bench/cotenant.sh MODEL 1200 560`: a 490 MB SQLite database (`bench/make_db.py`) answering random primary-key lookups, and an engine generating 160 tokens, in one 1200 MiB cgroup. The database runs on CPU 0 and the engine on CPU 1 with one thread, so only memory and disk are shared. SQLite's own cache is 2 MiB, so like most databases on a small server it relies on the operating system's page cache. Latencies come from per-second histograms with about 9% resolution. Medians of three runs:

| Next to the database | p50 | p99 | p99.9 | Lookups/s | Database disk reads | Engine |
|---|---|---|---|---|---|---|
| Nothing | 6 µs | 14 µs | 30 µs | 131,800 | 0 MiB | |
| llama.cpp (mmap) | 12 µs | 156 µs | 371 µs | 28,600 | 836 MiB | 15.4 tok/s |
| llama.cpp (no repack) | 9 µs | 131 µs | 286 µs | 49,400 | 588 MiB | 14.7 tok/s |
| Tubali (560 MiB budget) | 8 µs | 25 µs | 42 µs | 101,400 | 0 MiB | 14.9 tok/s |

The three runs:

| Next to the database | p99 | Lookups/s | Disk reads |
|---|---|---|---|
| Nothing | 15, 14, 14 µs | 131,800 / 130,900 / 133,700 | 0, 0, 0 MiB |
| llama.cpp (mmap) | 202, 156, 156 µs | 22,700 / 31,000 / 28,600 | 764, 836, 850 MiB |
| llama.cpp (no repack) | 131, 131, 143 µs | 49,400 / 52,500 / 48,900 | 597, 588, 567 MiB |
| Tubali | 21, 25, 30 µs | 110,400 / 101,400 / 97,500 | 0, 0, 0 MiB |

The model file (784 MiB) and the database (490 MiB) do not both fit in 1200 MiB. llama.cpp leaves the choice of what stays in memory to the kernel, which evicts the database's pages. Tubali keeps to its budget and reads experts with direct I/O, so the database's pages stay. The database still loses some throughput next to Tubali (about 23%): the engine's memory traffic and disk reads are shared.

## Speed with everything in memory

Granite 3.1 1B-A400M, 64-token prompt, back-to-back runs on the same machine:

| | Prompt (1 thread) | Prompt (2 threads) | Generation (1 thread) | Generation (2 threads) |
|---|---|---|---|---|
| llama.cpp (no repack) | 124 to 132 tok/s | 150 to 158 | 20.5 | 30.8 |
| Tubali | 85 to 94 | 118 to 136 | 19 to 20 | 28 to 29 |

llama.cpp uses AVX-512 VNNI kernels for prompts on this CPU. Tubali's prompt kernels are AVX2 and AVX-512 without VNNI.

## Correctness

`tools/check_matrix.sh` runs 64 small test models (8 architectures × 8 quantization types, made with `tools/make_model.py` and llama.cpp's quantizer) through both engines:

- relative difference of the logits from llama.cpp's: 2e-5 to 1.3e-4 in F32, up to about 2% in quantized formats where llama.cpp uses different batch kernels; the top token agrees on almost every position
- streaming experts with only 6 slots gives bit-identical logits to holding the model in memory
- the last position of a whole-prompt pass is bit-identical to the same position computed one token at a time (batch invariance)

On the real Granite model in F32, the mean KL divergence between Tubali's and llama.cpp's token distributions is 0.00000 (maximum 0.00001) and the top token agrees 100% of the time.

## Reproducing

```sh
cargo build --release
bench/limit.sh model.gguf 400           # needs root, cgroup v1, llama-bench on the PATH
bench/make_db.py && bench/cotenant.sh model.gguf 1200 560
TUBALI_PROFILE=1 target/release/tubali bench model.gguf --json   # where the time goes
```
