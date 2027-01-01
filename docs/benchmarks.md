# Benchmarks

All numbers below were measured on 25 December 2026 on one VM, and every table compares engines run back to back in the same window. The 30B-class and database tables come from version 0.1.0, measured after the VM restarted at 15:13 (UTC+1). The Granite tables and guessing ahead come from the current code, which prefetches weights in software (see the changelog), measured after another restart at 21:20.

**Machine:** a cloud VM with 2 vCPUs (Intel Xeon @ 2.1 GHz, AVX-512 with VNNI, and AMX tile units), 8 GB of RAM and a virtual disk. Its two cores share hardware with other tenants, so numbers move a few percent between runs.

**Disk:** how fast a file reads on this VM depends on when it was written. Files written after its restart read at 3 to 3.7 GB/s with 8 random 300 KB direct reads in flight, like a local NVMe drive. Files written before it read at about 0.8 GB/s however many reads are in flight, like a cloud network disk or a budget VPS. `tools/dread.c` measures this. The Granite tests run twice, on a fresh copy of the file ("fast disk") and on the original ("slow disk"); the 30B files are fresh. Both engines read the same file in each comparison.

**llama.cpp:** built from source the same day with native CPU flags. "mmap" is its default; "no repack" turns off its rearranged weight copies (`--repack 0`); "no mmap" reads the whole model into memory (`--load-mode none`).

**Input:** both engines read a prompt of random tokens, then generate by feeding random tokens one at a time, which is what `llama-bench` does (`tubali bench --feed random`, the default). Speeds are tokens per second.

## A real 21B model in 3 to 4 GB

gpt-oss-20b in MXFP4: OpenAI's open mixture of experts, 21B parameters of which 3.6B are used per token, 24 layers of 32 experts with 4 used per token, a 12.1 GB file of which 1.81 GiB is always used. `bench/limit.sh gpt-oss-20b-MXFP4.gguf LIMIT 2 64 32`: a 64-token prompt and 32 generated tokens, each engine alone in a cgroup memory limit, page cache emptied before each run, 2 threads, one run each (26 December 2026). Prompt / generation, tokens per second:

| Memory limit | llama.cpp (mmap) | llama.cpp (no repack) | llama.cpp (no mmap) | Tubali | Disk read: llama.cpp / Tubali |
|---|---|---|---|---|---|
| 4 GiB | won't load | 3.8 / 0.95 | won't load | **7.3 / 2.09** | 35.1 / 15.1 GiB |
| 3 GiB | not run | not run | not run | 6.0 / 0.51 | 47.8 GiB (Tubali) |

llama.cpp's default and no-mmap modes stop at load, each asking for a 10.2 GB buffer. In 4 GiB Tubali's expert cache holds about a fifth of the 768 experts and 77% of the experts a token needs are already there; in 3 GiB it holds a tenth and 44%.

This VM's disk was slow and uneven that day: 0.03 to 0.74 GB/s in `tools/dread.c` and `dd` tests, against about 3 GB/s for the 30B-class runs below. Both engines would be faster on a normal NVMe disk; Tubali's lead comes from reading 2.3 times less.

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

IBM Granite 3.1 1B-A400M Instruct, Q4_K_M: a 784 MiB file, of which 85 MiB is used for every token and 698 MiB are experts (32 per layer, 8 used per token). `bench/limit.sh MODEL LIMIT 2 64 64`: a 64-token prompt, 64 generated tokens; Tubali gets the limit minus 16 MiB as its budget. Generation speed, tokens per second; Tubali's are medians of 3 runs, llama.cpp's one run each:

**Fast disk (3 GB/s)**

| Limit | llama.cpp (mmap) | llama.cpp (no repack) | llama.cpp (no mmap) | Tubali | Tubali cache hits |
|---|---|---|---|---|---|
| 1200 MiB | 43.8 | 38.3 | 43.9 | **73.1** (all in RAM) | |
| 600 MiB | killed | 20.1 | killed | **56.2** | 91% |
| 400 MiB | killed | 6.1 | killed | **28.8** | 72% |
| 300 MiB | killed | 3.7 | killed | **14.4** | 36% |
| 200 MiB | killed | 3.1 | killed | **15.4** | 3% |

**Slow disk (0.8 GB/s)**

| Limit | llama.cpp (mmap) | llama.cpp (no repack) | llama.cpp (no mmap) | Tubali | Tubali cache hits |
|---|---|---|---|---|---|
| 1200 MiB | 44.3 | 38.6 | 44.0 | **68.3** (all in RAM) | |
| 600 MiB | killed | 12.1 | killed | **27.3** | 90% |
| 400 MiB | killed | 3.2 | killed | **8.0** | 72% |
| 300 MiB | killed | 1.3 | killed | **3.8** | 35% |
| 200 MiB | killed | 1.2 | killed | **3.9** | 3% |

"Killed" means the kernel's out-of-memory killer stopped it. Cache hits count experts already in memory or being read ahead when needed. Prompt speed under a limit: Tubali 131 to 154 tokens/s against llama.cpp's 109 to 134 on the fast disk, 60 to 67 against 45 to 65 on the slow one. At 200 MiB llama.cpp reads about 30 GiB from disk and Tubali 12 GiB.

With everything in memory (the 1200 MiB rows), Tubali generates at 68 to 73 tokens/s against llama.cpp's 38 to 44. Prompt speeds in memory come from the current code (next section). Generation on a CPU mostly waits for memory: Tubali requests each matrix's weights 4 KiB ahead of the row it is computing, because the hardware prefetcher stops at every 4 KiB page. Version 0.1.0, without that, generated at 37.

## Dense models from Hugging Face

Six models from Hugging Face in memory, 2 threads, on 26 December 2026 (afternoon, after the K-quant AMX rewrite and the feed-forward slabs). This VM's speed moves with its host's load (llama.cpp's own numbers moved by 15% over the day), so the two engines were run in turns and the best run of each is shown: `bench/vs_llama.sh -t 2` runs `tubali bench MODEL --prompt-len 512 --gen 1 --runs 2 --batch 256` (and `--batch 512`) and `--prompt-len 8 --gen 128 --runs 2` for generation, against `llama-bench -p 512 -n 128 -r 2` (best sample), twice in turns; Phi-4-mini and Gemma 4 E2B four times, because the host was busy during their first round. Tokens per second:

| Model | 512-token prompt: Tubali (batch 256 / 512) | llama.cpp | 128 generated: Tubali | llama.cpp |
|---|---|---|---|---|
| Qwen3 0.6B Q8_0 | 433 / 421 | 321 | 35.4 | 35.8 |
| Qwen3.5 0.8B Q8_0 | 282 / 300 | 173 | 27.5 | 25.8 |
| Gemma 3 1B instruct Q4_K_M | 292 / 352 | 103 | 22.7 | 14.9 |
| Gemma 4 E2B instruct Q4_K_M | 212 / 233 | 232 | 9.7 | 7.7 |
| Qwen3 4B Q4_K_M | 124 / 125 | 49 | 6.1 | 5.0 |
| Phi-4-mini instruct Q4_K_M | 139 / 114 | 55 | 6.0 | 4.9 |

That morning, before the rewrite, the same table read (prompt at batch 256): Qwen3 0.6B 388 against 328, Qwen3.5 282 against 182, Gemma 3 227 against 101, Gemma 4 E2B 120 against 247, Qwen3 4B 78 against 51, Phi-4-mini 95 against 56. Generation was 42.2, 32.5, 26.1, 11.3, 7.1 and 6.4 against 39.6, 30.1, 17.5, 8.2, 5.3 and 5.1: the host was faster then, for both engines. Generation on the smallest model is even, with either engine ahead by a few percent from run to run.

llama.cpp uses AMX on this machine too (its "AMX" weight buffers, repacked at load time). Tubali's prompts now use AMX for every format in these files: Q8_0, Q4_0, Q5_0, IQ4_NL, MXFP4, Q4_K, Q5_K and Q6_K (see docs/architecture.md, "K-quants on AMX"). On one core a 12,288 x 1,536 Q4_K matrix times 512 tokens runs at 340 to 390 billion multiply-adds a second (250 before the rewrite) and Q6_K at about 320 (123 with VNNI); two cores reach 590 to 670 (`cargo run --release -p tubali-core --example gbench`). Gemma 4 E2B's prompts are the closest race: level with llama.cpp at batch 512 in the best runs, at 0.9 of its speed at the default batch of 256, and 0.8 when the host is busy. On one thread, run in turns later the same day, Tubali read them at 119 tok/s (batch 256) and 122 (batch 512) against llama.cpp's 124, and generated 5.4 tok/s against 4.4. Taken apart on one core, Tubali's Q4_K tile kernel spends about 12 ms of a 12,288 x 1,536 x 512 product in the tile unit and 9 ms in the float steps that follow each block, and the two barely overlap: that is the next thing to fix. Its feed-forward layers are 8 times as wide as the model (12,288 against 1,536) and take about 60% of Tubali's time; a profile of llama.cpp on the same prompt puts its Q4_K tile kernel at about 440 billion multiply-adds a second per core, against Tubali's 340, which is where the rest of the gap is. Tubali's default is 256 prompt tokens per pass and llama.cpp's 512; the larger pass suits Gemma and Qwen3.5, the smaller one Phi-4-mini and Qwen3 0.6B.

## Gemma 4 E2B after 31 December

Gemma 4 E2B's last 20 of 35 layers read keys and values from earlier layers and store none. A token whose output nobody asked for cannot change anything after the first of them, so from there on Tubali runs only the rows that give output (llama.cpp does the same, see `prune_shared` in its `src/models/gemma4.cpp`). Those 20 layers have the 12,288-wide feed-forward blocks, about 70% of the model's work per token. Logits are the same bit for bit; `TUBALI_NO_PRUNE=1` turns it off.

Two cores of an Intel Xeon with AVX-512 VNNI and no AMX (a different VM from the table above), llama.cpp built from source for that CPU (`GGML_NATIVE=ON`), `tubali bench --prompt-len 512 --batch 256` and `--prompt-len 8 --gen 128` against `llama-bench -p 512 -n 128 -r 1`, three rounds in turns, tokens per second:

| round | prompt: Tubali | llama.cpp | generation: Tubali | llama.cpp |
|---|---|---|---|---|
| 1 | 234.5 | 154.9 | 8.83 | 7.97 |
| 2 | 237.4 | 157.0 | 8.87 | 7.61 |
| 3 | 233.0 | 154.7 | 8.72 | 7.86 |

Both engines built for AVX2 only (`TUBALI_NO_AVX512=1`; llama.cpp with `GGML_NATIVE=OFF GGML_AVX2=ON`), 512-token prompts, three rounds while the host was busy: Tubali 169.5, 114.9 and 115.9 against llama.cpp's 129.1, 126.2 and 64.8. Before the change Tubali read 34 to 39. The same day, Tubali's AVX2 K-quant prompt kernels began adding byte products as 16-bit numbers for as many steps as cannot overflow before scaling them: on one core, 12,288 x 1,536 times 256 tokens, Q4_K went from 67 to 85 billion multiply-adds a second, Q5_K from 68 to 84 and Q6_K from 62 to 71, with the same results.

## Prompts

Granite 3.1 1B-A400M Q4_K_M in memory, 2 threads, random tokens, measured one after the other on the same machine (26 December 2026): `tubali bench MODEL --prompt-len N --gen 64 --runs 4 --mode ram --batch 512` against `llama-bench -p 64,512 -n 64 -r 3`, with repacking on (llama.cpp's default) and off.

| | 64-token prompt | 512-token prompt | generation |
|---|---|---|---|
| Tubali | 314 to 340 | 330 to 342 | 61 to 72 |
| llama.cpp, default | 162 | 171 | 41.5 |
| llama.cpp, repacking off | 246 | 334 | 39.6 |

The CPU (Xeon, 2 vCPUs) has AVX-512 VNNI. Tubali's K-quant batch kernels unpack each weight block once for 16 activation rows at a time and multiply with VNNI; on CPUs with AVX2 only (AMD Zen 2 and 3) they use `maddubs` instead and read prompts at about two thirds of this speed. Attention reads keys in chunks of 16 with a running softmax.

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

Granite 3.1 1B-A400M in memory, 2 threads, greedy, 160 tokens per prompt, medians of 5 runs with guessing off and on taken in turn (`bench/guess.sh`), current code. The prompts are in `bench/guess_prompts.tsv`: fix the spelling in a paragraph, turn an invoice into JSON, add type hints to a function, and write a story.

| prompt | off (tokens/s) | on (tokens/s) | change | guesses kept | model steps for 160 tokens |
|---|---|---|---|---|---|
| rewrite | 70.8 | 73.0 | +3.2% | 70% | 114 |
| json | 68.8 | 72.0 | +4.8% | 66% | 112 |
| code | 70.5 | 70.8 | +0.4% | 58% | 138 |
| story | 72.8 | 71.9 | -1.3% | no guesses | 160 |

The text is identical with guessing on and off for every prompt, through `tubali run` and through the server. The story row is noise: with no guesses made, both runs do the same work.

The gain is small on a mixture-of-experts model because every token in a step brings its own 8 experts, so checking guesses reads more weights than generating one token. Before weights were prefetched, generation waited longer on memory and the same guesses gave +17% on the rewrite and +21% on JSON.

### With a draft model

Qwen3 4B Q4_K_M with Qwen3 0.6B Q8_0 as the draft model (`--model-draft`), in memory, 2 threads, greedy, 96 tokens of one explanatory answer, two runs of each taken in turn on 1 January 2027 (this VM's speed moves with its host's load, so read the gain as a range, not a point):

| | generation (tokens/s) | model steps for 96 tokens | draft tokens kept |
|---|---|---|---|
| no draft model (guessing from earlier text only) | 7.17, 6.91 | 93 | 2 of 3 |
| with the draft model | 7.83, 7.61 | 70 | 25 of 29 |

That is about +9%. The draft model is right 83 to 86% of the time and saves a quarter of the steps, but on two cores the 0.6B model's own steps cost about what those saved steps do. The output text is identical with and without the draft model (checked byte for byte on this prompt).

## Correctness

`tools/check_matrix.sh` runs the small test models made with `tools/make_model.py` and llama.cpp's quantizer through both engines: 15 architectures (Llama, Mixtral, Qwen2, Qwen3, Qwen2-MoE, Qwen3-MoE, Qwen3.5, Qwen3.5-MoE, OLMoE, Granite MoE, Gemma 3, Gemma 4 (dense, MoE, and with per-layer embeddings and shared KV), Phi-3, gpt-oss, Muse Glimmer) in F32, Q2_K, Q3_K_M, Q4_0, Q4_K_M, Q5_K_M, Q6_K and Q8_0, the newer three also in IQ4_NL, IQ4_XS and (gpt-oss) MXFP4, and Llama and Qwen3 in IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ2_M, IQ3_XXS, IQ3_S and IQ3_M (quantized with an importance matrix from `llama-imatrix`):

- relative difference of the logits from llama.cpp's: 1e-5 to 6e-4 in F32 (Gemma 3's upper end comes from llama.cpp computing GELU through an f16 table), up to about 3% in quantized formats where llama.cpp rounds activations and probabilities through f16; the top token agrees on almost every position. The test models' sliding windows are 5 tokens, so the 15-token checks cross them; over 200 tokens the differences stay the same
- streaming experts with only 6 slots gives bit-identical logits to holding the model in memory
- the last position of a whole-prompt pass is bit-identical to the same position computed one token at a time (batch invariance)

On the real Granite model in F32, the mean KL divergence between Tubali's and llama.cpp's token distributions is 0.00000 (maximum 0.00001) and the top token agrees 100% of the time.

Real models from Hugging Face, against llama.cpp on the same text (the first part of this repository's README), Q4_K_M files except where noted:

| Model | Tokens | Mean KL divergence from llama.cpp | Top token agrees | llama.cpp against itself (flash attention on vs off) | Perplexity, Tubali / llama.cpp |
|---|---|---|---|---|---|
| Gemma 3 1B instruct | 600 | 0.0062 | 96.3% | 0.0049 | 46.2 / 46.7 |
| Phi-4-mini instruct | 400 | 0.0059 | 96.8% | 0.0065 | 29.1 / 29.0 |
| Qwen3.5 0.8B (Q8_0, ggml-org) | 600 | 0.0009 | 98.2% | 0.0007 | 26.29 / 26.26 |
| Qwen3 0.6B (Q8_0, ggml-org) | 600 | 0.0016 | 97.8% | 0.0014 | 37.55 / 37.59 |
| Gemma 4 E2B instruct (bartowski) | 400 | 0.026 | 92.5% | 0.027 | 160.7 / 156.3 (160.6 without flash attention) |

All tokenize the text exactly as llama.cpp does. Gemma 4 does not scale its attention scores, so small rounding differences move its outputs more than other models': llama.cpp's own two attention paths differ by as much as Tubali differs from either. On the synthetic Gemma 4 models, with llama.cpp's GELU imitated (`TUBALI_GELU_F16=1`: llama.cpp looks GELU up in a table of f16 values, Tubali computes it in f32), the mixture-of-experts model in Q8_0 matches llama.cpp to 1e-7. The differences from llama.cpp are the size of llama.cpp's own differences between its two attention paths, which round through f16 in different places.

Across CPUs: the logits are bit-identical between the AMX, AVX-512 VNNI, AVX2-only (`TUBALI_NO_VNNI=1`), scalar (`TUBALI_NO_SIMD=1`) and ARM NEON paths (checked under qemu), for every format (Q8_0, Q4_0, MXFP4 and IQ4_NL too since 26 December), including mixtures of experts with float routers and Qwen3.5's recurrent layers, and packed and unpacked matrices give the same bits. Sliding-window rings give bit-identical logits to keeping every position, and a draft model gives the same greedy text as running without one.

## Reproducing

```sh
cargo build --release
bench/limit.sh model.gguf 400                       # needs root, cgroup v1, llama-bench on the PATH
bench/limit.sh gpt-oss-20b-MXFP4.gguf 4096 2 64 32  # the 21B model in 4 GiB
tools/make_big_model.py --routing uniform --out big.gguf && bench/limit.sh big.gguf 4096 2 16 16
bench/make_db.py && bench/cotenant.sh model.gguf 1200 560
bench/guess.sh model.gguf 5 2                       # guessing ahead off and on, 5 runs each, 2 threads
bench/vs_llama.sh -t 2 model.gguf...                # whole models against llama-bench, in turns
cargo run --release -p tubali-core --example gbench # one batch matrix product (GB_TYPE, GB_ROWS, GB_COLS, GB_TOKS, GB_THREADS)
TUBALI_PROFILE=1 target/release/tubali bench model.gguf --json   # where the time goes, routing spread, and
                                                                 # how often each read-ahead guess was right
gcc -O2 -pthread -o dread tools/dread.c && ./dread model.gguf 8 300 5   # the disk's random-read speed
```
