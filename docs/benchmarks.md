# Benchmarks

All numbers below were measured on 25 December 2026, on one VM, after it restarted at 15:13 UTC+1; every table compares engines run back to back in the same window.

**Machine:** a cloud VM with 2 vCPUs (Intel Xeon @ 2.1 GHz, AVX-512 with VNNI), 8 GB of RAM and a virtual disk. Its two cores share hardware with other tenants, so numbers move a few percent between runs.

**Disk:** how fast a file reads depends on when it was written. Files written after the VM's restart (the 30B test files) read at about 3 GB/s with 8 random 300 KB direct reads in flight, like a local NVMe drive. The Granite file, written before the restart, reads at about 0.8 GB/s however many reads are in flight, like a cloud network disk or a budget VPS. `tools/dread.c` measures this. Both engines read the same files, so each comparison is fair, but streaming speeds depend on the disk.

**llama.cpp:** built from source the same day with native CPU flags. "mmap" is its default; "no repack" turns off its rearranged weight copies (`--repack 0`); "no mmap" reads the whole model into memory (`--load-mode none`).

**Input:** both engines read a prompt of random tokens, then generate by feeding random tokens one at a time, which is what `llama-bench` does (`tubali bench --feed random`, the default). Speeds are tokens per second.

## A 30B-class model in 2 to 4 GB

`tools/make_big_model.py` writes a file with Qwen3-30B-A3B's exact layout: 48 layers, 128 experts per layer, 8 used per token, 30.5B parameters of which 3.35B are used per token, 17.3 GiB in a Q4_K_M-like mix. The weights are random (the test machine can't download models), so speed, memory and disk reads are those of the real layout, and the text it writes is nonsense.

Random weights don't route tokens like a trained model, so we built two versions that bracket one:

- **Concentrated:** in a deep network with random weights, the tokens' internal states converge layer by layer, so deep layers send most tokens to a few experts. Over a run, 18 of 128 experts per layer get used on average, and the busiest tenth of experts gets 95% of the choices. Easier to cache than any real model.
- **Even** (`--routing uniform`): each token keeps its own state and is routed at random. 111 of 128 experts per layer get used, as chance predicts. The worst case for a cache.

For comparison, the real Granite model below sends 31% to 43% of its choices to its busiest tenth of experts.

`bench/limit.sh MODEL LIMIT 2 16 16`: a 16-token prompt and 16 generated tokens, each engine alone in a cgroup memory limit, page cache emptied before each run, 2 threads.

| Memory limit | Routing | llama.cpp (mmap) | llama.cpp (no repack) | Tubali | Disk read: llama.cpp / Tubali |
|---|---|---|---|---|---|
| 4 GiB | concentrated | won't load | 3.20 | **5.11** | 23.5 / 4.4 GiB |
| 4 GiB | even | won't load | 0.94 | **2.28** | 49.4 / 28.2 GiB |
| 2 GiB | concentrated | won't load | 0.61 | **1.86** | 57.1 / 23.3 GiB |
| 2 GiB | even | won't load | 0.58 | **2.18** | 66.1 / 29.4 GiB |

Generation speed. Prompt speed: Tubali 11.6 to 11.8 tokens/s against llama.cpp's 6.0 to 6.5 with concentrated routing, and 3.6 to 3.9 against 1.8 to 1.9 with even routing.

llama.cpp's default mode doesn't load in 4 GiB: it tries to set aside 13.6 GB for a rearranged copy of the weights. Its no-mmap mode needs the whole 17.3 GiB in memory. With repacking off it runs, by letting the kernel page the file in and out.

Tubali stayed inside its budget (its own peak was 1.9 GiB in the 2 GiB box). Below a few GB its speed is set by the disk: with even routing each token needs about 1.1 GB of experts, and prediction keeps the reads running while it computes. On a faster disk it goes faster.

## A small model inside a memory limit

IBM Granite 3.1 1B-A400M Instruct, Q4_K_M: a 784 MiB file, of which 85 MiB is used for every token and 698 MiB are experts (32 per layer, 8 used per token). `bench/limit.sh MODEL LIMIT 2 64 64`: a 64-token prompt, 64 generated tokens; Tubali gets the limit minus 16 MiB as its budget.

| Limit | llama.cpp (mmap) | llama.cpp (no repack) | llama.cpp (no mmap) | Tubali | Tubali cache hits |
|---|---|---|---|---|---|
| 1200 MiB | 44.1 | 39.6 | 44.6 | 41.4 (all in RAM) | |
| 600 MiB | killed | 11.0 | killed | 11.0 | 92% |
| 400 MiB | killed | 3.2 | killed | **4.1** | 67% |
| 300 MiB | killed | 1.2 | killed | **3.5** | 39% |
| 200 MiB | killed | 1.2 | killed | **3.6** | 2% |

Generation speed. "Killed" means the kernel's out-of-memory killer stopped it. Prompt speed under a limit: Tubali 62 to 65 tokens/s against llama.cpp's 44 to 47. Disk reads at 200 MiB: llama.cpp 30.3 GiB, Tubali 12.1 GiB.

With everything in memory (the 1200 MiB row), prompt speed is 182 tokens/s for Tubali against llama.cpp's 164 (default) and 246 (no repack).

## Next to a database

`bench/cotenant.sh MODEL 1200 560`: a 490 MB SQLite database (`bench/make_db.py`) answering random primary-key lookups, and an engine generating 160 tokens, in one 1200 MiB cgroup. The database runs on CPU 0 and the engine on CPU 1 with one thread, so only memory and disk are shared. SQLite's own cache is 2 MiB, so like most databases on a small server it relies on the operating system's page cache. Latencies come from per-second histograms with about 9% resolution. Medians of three runs:

| | lookup p50 | p99 | p99.9 | lookups/s | database disk reads | engine speed |
|---|---|---|---|---|---|---|
| database alone | 6 µs | 14 µs | 28 µs | 133,500 | 0 MiB | |
| with llama.cpp (mmap) | 9 µs | 185 µs | 962 µs | 26,000 | 702 MiB | 18.2 tok/s |
| with llama.cpp (no repack) | 7 µs | 170 µs | 623 µs | 48,100 | 532 MiB | 16.4 tok/s |
| with Tubali (560 MiB budget) | 6 µs | 15 µs | 30 µs | 132,800 | 0 MiB | 8.9 tok/s |

The model file (784 MiB) and the database (490 MB) do not both fit in 1200 MiB. llama.cpp leaves the choice of what stays in memory to the kernel, which evicts the database's pages: lookups slow down 20 to 30 times at the tail and the database answers a fifth as many. Tubali keeps to its budget and reads experts with direct I/O, so the database's pages stay and it runs as if alone.

The price is generation speed. In 560 MiB Tubali reads experts from the disk, about 25 MB per token, and on this file's 0.8 GB/s disk it generates about half as fast as llama.cpp does with the database's memory.

## Correctness

`tools/check_matrix.sh` runs 64 small test models (8 architectures × 8 quantization types, made with `tools/make_model.py` and llama.cpp's quantizer) through both engines:

- relative difference of the logits from llama.cpp's: 2e-5 to 1.3e-4 in F32, up to about 2% in quantized formats where llama.cpp uses different batch kernels; the top token agrees on almost every position
- streaming experts with only 6 slots gives bit-identical logits to holding the model in memory
- the last position of a whole-prompt pass is bit-identical to the same position computed one token at a time (batch invariance)

On the real Granite model in F32, the mean KL divergence between Tubali's and llama.cpp's token distributions is 0.00000 (maximum 0.00001) and the top token agrees 100% of the time.

## Reproducing

```sh
cargo build --release
bench/limit.sh model.gguf 400                       # needs root, cgroup v1, llama-bench on the PATH
tools/make_big_model.py --routing uniform --out big.gguf && bench/limit.sh big.gguf 4096 2 16 16
bench/make_db.py && bench/cotenant.sh model.gguf 1200 560
TUBALI_PROFILE=1 target/release/tubali bench model.gguf --json   # where the time goes, and routing spread
```
