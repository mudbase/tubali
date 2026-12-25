# Benchmarks

All numbers below were measured on 25 December 2026, on one VM, after it restarted at 15:13 UTC+1; every table compares engines run back to back in the same window.

**Machine:** a cloud VM with 2 vCPUs (Intel Xeon @ 2.1 GHz, AVX-512 with VNNI), 8 GB of RAM and a virtual disk. Its two cores share hardware with other tenants, so numbers move a few percent between runs.

**Disk:** how fast a file reads on this VM depends on when it was written. Files written after its restart read at about 3 GB/s with 8 random 300 KB direct reads in flight, like a local NVMe drive. Files written before it read at about 0.8 GB/s however many reads are in flight, like a cloud network disk or a budget VPS. `tools/dread.c` measures this. The Granite tests run twice, on a fresh copy of the file ("fast disk") and on the original ("slow disk"); the 30B files are fresh. Both engines read the same file in each comparison.

**llama.cpp:** built from source the same day with native CPU flags. "mmap" is its default; "no repack" turns off its rearranged weight copies (`--repack 0`); "no mmap" reads the whole model into memory (`--load-mode none`).

**Input:** both engines read a prompt of random tokens, then generate by feeding random tokens one at a time, which is what `llama-bench` does (`tubali bench --feed random`, the default). Speeds are tokens per second.

## A 30B-class model in 2 to 4 GB

`tools/make_big_model.py` writes a file with Qwen3-30B-A3B's exact layout: 48 layers, 128 experts per layer, 8 used per token, 30.5B parameters of which 3.35B are used per token, 17.3 GiB in a Q4_K_M-like mix. The weights are random (the test machine can't download models), so speed, memory and disk reads are those of the real layout, and the text it writes is nonsense.

Random weights don't route tokens like a trained model, so we built two versions that bracket one:

- **Concentrated:** in a deep network with random weights, the tokens' internal states converge layer by layer, so deep layers send most tokens to a few experts. Over a run, 18 of 128 experts per layer get used on average, and the busiest tenth of experts gets 95% of the choices. Easier to cache than any real model.
- **Even** (`--routing uniform`): each token keeps its own state and is routed at random. 111 of 128 experts per layer get used, as chance predicts. The worst case for a cache.

For comparison, the real Granite model below sends 31% to 43% of its choices to its busiest tenth of experts.

`bench/limit.sh MODEL LIMIT 2 16 16`: a 16-token prompt and 16 generated tokens, each engine alone in a cgroup memory limit, page cache emptied before each run, 2 threads. The files read at about 3 GB/s.

| Memory limit | Routing | llama.cpp (mmap) | llama.cpp (no repack) | Tubali | Disk read: llama.cpp / Tubali |
|---|---|---|---|---|---|
| 4 GiB | concentrated | won't load | 3.48 | **5.18** | 27.2 / 4.0 GiB |
| 4 GiB | even | won't load | 0.97 | **2.98** | 60.6 / 26.3 GiB |
| 2 GiB | concentrated | won't load | 0.58 | **2.05** | 62.7 / 21.6 GiB |
| 2 GiB | even | won't load | 0.63 | **2.63** | 80.2 / 28.3 GiB |

Generation speed. Prompt speed: Tubali 11.1 to 12.9 tokens/s against llama.cpp's 5.8 to 6.9 with concentrated routing, and 4.0 to 4.2 against 1.5 to 2.0 with even routing.

llama.cpp's default mode doesn't load in 4 GiB: it tries to set aside 13.6 GB for a rearranged copy of the weights. Its no-mmap mode needs the whole 17.3 GiB in memory. With repacking off it runs, by letting the kernel page the file in and out.

Tubali's own memory peaked at 1.53 GiB under its 2 GiB budget (the cgroup's peak also counts page cache left from loading, which the kernel takes back). Below a few GB its speed is set by the disk: with even routing each token needs about 0.9 GB of experts.

Reading ahead works better on one of these files than it would on a real model. Tubali guesses coming layers' experts with their routers (see [architecture](architecture.md)). With even routing the file's layers barely change a token's state, so 98% of the guesses one layer ahead are right, against 88 to 90% on Granite; with concentrated routing, 76%. Without reading ahead, Tubali generates 2.5 tokens/s at 4 GiB with even routing.

## A small model inside a memory limit

IBM Granite 3.1 1B-A400M Instruct, Q4_K_M: a 784 MiB file, of which 85 MiB is used for every token and 698 MiB are experts (32 per layer, 8 used per token). `bench/limit.sh MODEL LIMIT 2 64 64`: a 64-token prompt, 64 generated tokens; Tubali gets the limit minus 16 MiB as its budget. Generation speed, tokens per second:

**Fast disk (3 GB/s)**

| Limit | llama.cpp (mmap) | llama.cpp (no repack) | llama.cpp (no mmap) | Tubali | Tubali cache hits |
|---|---|---|---|---|---|
| 1200 MiB | 34.1 | 38.2 | 44.0 | 37.6 (all in RAM) | |
| 600 MiB | killed | 18.6 | killed | **34.5** | 91% |
| 400 MiB | killed | 6.3 | killed | **23.5** | 72% |
| 300 MiB | killed | 3.6 | killed | **12.8** | 36% |
| 200 MiB | killed | 2.8 | killed | **12.4** | 3% |

**Slow disk (0.8 GB/s)**

| Limit | llama.cpp (mmap) | llama.cpp (no repack) | llama.cpp (no mmap) | Tubali | Tubali cache hits |
|---|---|---|---|---|---|
| 1200 MiB | 43.3 | 37.7 | 43.5 | 36.6 (all in RAM) | |
| 600 MiB | killed | 10.9 | killed | **20.0** | 91% |
| 400 MiB | killed | 2.4 | killed | **7.5** | 72% |
| 300 MiB | killed | 1.2 | killed | **3.7** | 35% |
| 200 MiB | killed | 1.1 | killed | **3.7** | 3% |

"Killed" means the kernel's out-of-memory killer stopped it. Cache hits count experts already in memory or being read ahead when needed. Prompt speed under a limit: Tubali 119 to 131 tokens/s against llama.cpp's 105 to 117 on the fast disk, 57 to 62 against 42 to 45 on the slow one. At 200 MiB llama.cpp reads about 30 GiB from disk and Tubali 12 GiB.

With everything in memory (the 1200 MiB rows), the engines are close: Tubali reads prompts at 159 to 180 tokens/s, against llama.cpp's 153 to 164 by default and 251 to 257 with repacking off, and generates at 37 against 34 to 44. The two runs of each llama.cpp mode differ by up to 9 tokens/s on this shared VM.

## Next to a database

`bench/cotenant.sh MODEL 1200 560`: a 490 MB SQLite database (`bench/make_db.py`) answering random primary-key lookups, and an engine generating 160 tokens, in one 1200 MiB cgroup. The database runs on CPU 0 and the engine on CPU 1 with one thread, so only memory and disk are shared. SQLite's own cache is 2 MiB, so like most databases on a small server it relies on the operating system's page cache. Latencies come from per-second histograms with about 9% resolution. Medians of three runs:

**Fast disk (3 GB/s)**

| | lookup p50 | p99 | p99.9 | lookups/s | database disk reads | engine speed |
|---|---|---|---|---|---|---|
| database alone | 6 µs | 18 µs | 28 µs | 134,200 | 0 MiB | |
| with llama.cpp (mmap) | 10 µs | 185 µs | 404 µs | 23,700 | 681 MiB | 18.6 tok/s |
| with llama.cpp (no repack) | 7 µs | 156 µs | 286 µs | 49,600 | 510 MiB | 16.8 tok/s |
| with Tubali (560 MiB budget) | 6 µs | 14 µs | 28 µs | 134,500 | 0 MiB | **20.4 tok/s** |

**Slow disk (0.8 GB/s)**

| | lookup p50 | p99 | p99.9 | lookups/s | database disk reads | engine speed |
|---|---|---|---|---|---|---|
| database alone | 6 µs | 15 µs | 28 µs | 134,500 | 0 MiB | |
| with llama.cpp (mmap) | 10 µs | 240 µs | 1,143 µs | 22,900 | 693 MiB | 17.6 tok/s |
| with llama.cpp (no repack) | 8 µs | 185 µs | 809 µs | 41,800 | 505 MiB | 15.2 tok/s |
| with Tubali (560 MiB budget) | 6 µs | 19 µs | 39 µs | 120,800 | 0 MiB | 15.6 tok/s |

The model file (784 MiB) and the database (490 MB) do not both fit in 1200 MiB. llama.cpp leaves the choice of what stays in memory to the kernel, which evicts the database's pages: the slowest lookups (p99.9) get 10 to 41 times slower and the database answers 17% to 37% as many. Tubali keeps to its budget and reads experts with direct I/O, so the database keeps its pages. On the fast disk it runs as if alone and Tubali generates faster than llama.cpp; on the slow disk the database loses about a tenth of its throughput to Tubali's disk reads, and the two engines generate at about the same speed.

## Guessing ahead

Granite 3.1 1B-A400M in memory, 2 threads, greedy, 160 tokens per prompt, medians of 5 runs with guessing off and on taken in turn (`bench/guess.sh`). The prompts are in `bench/guess_prompts.tsv`: fix the spelling in a paragraph, turn an invoice into JSON, add type hints to a function, and write a story.

| prompt | off (tokens/s) | on (tokens/s) | change | guesses kept | model steps for 160 tokens |
|---|---|---|---|---|---|
| rewrite | 38.7 | 45.2 | +16.9% | 66% | 106 |
| json | 38.7 | 46.9 | +21.1% | 74% | 105 |
| code | 38.8 | 39.4 | +1.7% | 39% | 139 |
| story | 39.1 | 39.1 | +0.1% | no guesses | 160 |

The text is identical with guessing on and off for every prompt, through `tubali run` and through the server. Through the server, with one request at a time and the time including the prompt, rewrite went from 34.2 to 37.9 tokens/s and JSON from 33.3 to 38.0.

The gain is held back by what bigger steps cost on a mixture-of-experts model: every token in a step brings its own 8 experts, so a step of 2 tokens took 1.65 times as long as a step of 1 here, and 4 tokens 2.2 times. A dense model, where the extra tokens share every weight, gains more from the same guesses.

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
bench/guess.sh model.gguf 5 2                       # guessing ahead off and on, 5 runs each, 2 threads
TUBALI_PROFILE=1 target/release/tubali bench model.gguf --json   # where the time goes, routing spread, and
                                                                 # how often each read-ahead guess was right
gcc -O2 -pthread -o dread tools/dread.c && ./dread model.gguf 8 300 5   # the disk's random-read speed
```
