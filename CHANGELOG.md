# Changelog

## 0.2.3 (1 January 2027)

New
- Licence files for the paid editions: a new crate, `tubali-license`, checks Ed25519-signed `tubali.lic` files on the server itself, with no call home. `tubali license status`, `install` and `machine-id`; `[license] file` in the server config, reported in one line when `tubali serve` starts; activation tokens from the licence API checked offline. A missing or expired licence never stops the engine. The file format is the licence shop's (docs/licence.md), and its public test vector is a test here

Faster
- Gemma 4 E2B and E4B read prompts about 3 times faster. Their last 20 layers read keys and values from earlier layers and store none, so a token whose output nobody asked for cannot change anything after that point; from the first such layer on, only the rows that give output go through (llama.cpp does the same). Logits are bit for bit the same. On 2 vCPUs, a 512-token prompt went from about 37 to 115-170 tokens/s, against llama.cpp's 65-129 on the same machine. `TUBALI_NO_PRUNE=1` turns it off
- Q4_K, Q5_K and Q6_K prompt kernels on AVX2 (CPUs without AVX-512, such as AMD Zen 3 and most desktops): byte products are added as 16-bit numbers for as many steps as cannot overflow before they are scaled, one instruction fewer per step. Q4_K 67 to 85, Q5_K 68 to 84 and Q6_K 62 to 71 GMAC/s per core. The integer sums do not change, so neither do the results

## 0.2.2 (26 December 2026)

New
- `tubali run` talks to instruct models the way they were trained: the prompt goes in as a chat message through the model's own chat template, and the answer comes out without the template's markers. Reasoning is off unless `--think` asks for it (Qwen3's thinking, gpt-oss at medium effort instead of low); when there is reasoning it goes to stderr, dimmed on a terminal, and the answer to stdout. `--raw` continues the prompt as plain text, as before. In chat the default length is 512 tokens (128 with `--raw`), and a reply cut short by `-n` says so

Docs
- README: what the memory limit covers. The budget holds the whole process; the KV cache is a fixed pool shared by all requests; a request that doesn't fit drops cached prompts first and then waits, so more requests mean more waiting, never more memory. With the plan gpt-oss-20b gets at three KV sizes

## 0.2.1 (26 December 2026)

New
- Models straight from Hugging Face: wherever a command takes a model file it also takes `owner/repo:QUANT`, `hf:owner/repo`, `hf:owner/repo/file.gguf` or a huggingface.co link. The file (every shard of a split model) is downloaded once with curl into `~/.cache/tubali` or `TUBALI_CACHE`, resumed if cut off, and used offline afterwards. Without a quantization the first of Q4_K_M, Q4_K_S, Q4_0, MXFP4, Q5_K_M, Q8_0 and IQ4_XS is taken; vision projectors are skipped. `HF_TOKEN` goes to curl through its standard input, so it never shows in the process list; `HF_ENDPOINT` picks a mirror

Fixes
- The memory budget now counts what the process holds before any weight is loaded (code, the GGUF metadata, tokenizer tables), measured at load, plus 24 MiB for threads and allocator slack. The fixed estimate it replaces missed big vocabularies: gpt-oss-20b (201K tokens, about 136 MiB before its weights) went up to 40 MiB past its budget and was killed in a cgroup of the same size. It now runs inside hard limits of 3 and 4 GiB. Small-vocabulary models lose a few MiB of expert cache (Granite: 9 MiB)

Benchmarks
- gpt-oss-20b inside a hard 4 GiB limit on 2 vCPUs: Tubali 7.3 prompt and 2.09 generation tokens/s, llama.cpp with repacking off 3.8 and 0.95 (its default and no-mmap modes don't load), reading 15.1 GiB from disk against 35.1. Tubali also runs it in 3 GiB, at 0.51

## 0.2.0 (26 December 2026)

Models and formats
- Qwen3.5, Qwen3.6 and Qwen3.8 (llama.cpp's `qwen35` and `qwen35moe`): Gated DeltaNet layers (a short convolution, then the gated delta rule with a recurrent state per request) with a full gated-attention layer every fourth, partial interleaved M-RoPE, mixtures of experts with a gated shared expert, fused or separate projections, and the multi-token prediction layer skipped. Matches llama.cpp on synthetic models (F32 to 2e-6, Q8_0 to 1e-7) and on the real Qwen3.5-0.8B (mean KL divergence 0.0009 over 600 tokens, llama.cpp against itself 0.0007; perplexity 26.30 against 26.26). Streaming the experts of the mixtures gives bit-identical results
- Intel AMX for prompts (Xeon 4th generation and later): Q8_0, Q4_0, Q5_0, IQ4_NL and MXFP4 multiply 16 tokens by 16 weight rows per tile instruction, and Q4_K and Q5_K too, with each sub-block's scale split into two parts that fit in the tiles (`q * (scale >> 3)` and `q * (scale & 7)`). Linux is asked for the tile state at start-up; `TUBALI_NO_AMX=1` turns it off. On 2 Xeon cores a 512-token prompt reads at 388 tok/s on Qwen3 0.6B Q8_0 (104 before; llama.cpp 328) and 95 on Phi-4-mini Q4_K_M (69 before; llama.cpp 56)
- One arithmetic for the 32-value formats (Q4_0, Q5_0, Q8_0, IQ4_NL, MXFP4) on every CPU: each block's exact integer sum, then `acc = fma(f32(s) * d_w, d_a, acc)`, as the K-quants do. x86 and ARM now give the same logits bit for bit for every format. The x86 kernels were rewritten for it: 16 rows at a time for one token (8 with AVX2 only), and batches that unpack 16 rows once for every token; Qwen3 0.6B Q8_0 prompts went from 104 to 205 tok/s before AMX
- Q8_0 matrices held in memory are laid out at load time in groups of 16 rows (the same bytes in the same place), so generation multiplies 16 rows with 8 VNNI instructions per block and streams whole cache lines; the AMX kernels read the blocks as tiles. `TUBALI_NO_PACK=1` keeps matrices as stored
- Matrices that read the same activations (Q, K and V; gate and up) run in one parallel loop, each thread taking a contiguous run of rows and then helping with what is left
- The Q8 activation block keeps its exact sum (an i16 next to the f16 `d * sum`)
- `check_matrix.sh` also checks batch invariance with 48-token prompts (the AMX path)
- Gemma 4 (E2B, E4B, 12B, 26B-A4B, 31B): layers with their own head sizes and KV head counts (sliding-window layers small, full layers large), full layers that take the keys as values, a norm on the values, proportional rope, unscaled attention, a scale on each layer's output, layers that read earlier layers' KV (E2B, E4B), per-layer token embeddings read from disk a row per token (E2B runs in 1.6 GB instead of 3.4), and the 26B-A4B's experts beside a dense MLP (fused gate and up, a scale per expert, a router on the scaled, unweighted norm). Its tokenizer (BPE on text with U+2581 spaces) matches llama.cpp's reference cases 46 of 46. The chat format works with reasoning (`<|channel>thought`) and tool calls (`<|tool_call>call:NAME{...}`). The real E2B matches llama.cpp as closely as llama.cpp's two attention paths match each other; streaming the 26B-A4B's experts gives bit-identical results
- A request's recurrent state is saved where later prompts usually part from it (before the second message and before the reply's header), so prompt caching works for these models too: the next turn of a chat and a new question after the same system prompt resume from a saved state. `--recurrent-seqs` / `engine.recurrent_seqs` bounds the memory kept for states (default 4 requests). Guessing ahead and draft models are off for them for now
- New architectures: Gemma 3 (sliding-window layers with their own rope, post norms, GELU), Phi-3, Phi-3.5 and Phi-4 (fused matrices, LongRoPE, partial rotary), gpt-oss (attention sinks, alternating sliding window, YaRN, biases on every expert, top-k-then-softmax routing) and Meta's Muse Glimmer 1.5 (normalized embeddings, a sigmoid gate on the attention output, rope only in the sliding-window layers, logit multiplier). Each matches llama.cpp on synthetic models in several formats
- New formats: MXFP4 (gpt-oss), IQ4_NL, IQ4_XS and the i-quants IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S (IQ2_M files), IQ3_XXS and IQ3_S (IQ3_M files). The i-quants and IQ4_XS compute an exact integer per block, like the K-quants
- RoPE scaling: YaRN and LongRoPE, computed as ggml does, and a separate rope for sliding-window layers
- Sliding-window layers keep a ring of KV (the window plus one step) instead of every position: Gemma 3 at long contexts needs about a sixth of the KV memory. Results are bit-identical to keeping everything

Speed
- K-quants on AMX rewritten, and Q6_K added (it used VNNI): the activations become aligned tiles once per batch (tiles read in place straddle cache lines and load at half speed), the weights are unpacked 16 rows of a block at a time into B tiles with each sub-block's scale split into digits that fit a byte (two for Q4_K and Q5_K, three signed ones for Q6_K), the minimums' term takes VNNI word products, and the tile unit, the float steps and the next block's unpacking overlap. Outputs of 8 MiB or more are written past the caches, and the matrix scratch buffers are 64-byte aligned for it. One core: a 12,288 x 1,536 Q4_K matrix times 512 tokens at 340 to 390 billion multiply-adds a second (250 before), Q6_K at 320 (123). On 2 Xeon cores, 512-token prompts: Gemma 4 E2B 120 to 188 tok/s (216 at batch 512; llama.cpp 275 that afternoon), Qwen3 4B 78 to 111 (llama.cpp 47), Phi-4-mini 95 to 141 (53), Gemma 3 1B 227 to 253 (302 at batch 512; 104)
- Float weights in batches (F32, F16, BF16) get an AVX-512 kernel, two rows and six tokens at a time, the same bits as the single-row dot: Gemma 4's per-layer projection takes a sixth of the time
- Attention: four queries that see the same keys (the heads of one token) update their outputs together, each value row loaded once for the four (Gemma 4 E2B's attention 0.48 s to 0.32 s per 512-token prompt), and chunks a query cannot reach are skipped
- The K-quant AMX kernels walk long rows (more activations than fit in a core's cache at once) in bands of row groups, so a thread's running sums stay under 512 KiB; before, they grew with the matrix, to tens of megabytes for a 1,024-token batch of a wide matrix. A test checks several K-ranges and bands against the single-row kernels bit for bit
- Feed-forward blocks with a batch of 16 tokens or more compute the gate and up projections 256 rows at a time and turn each slab into the down projection's quantized input while it is in cache, instead of writing both outputs to memory and reading them back for the gated activation and again for quantizing (same bits; `TUBALI_NO_FFN_SLABS=1` turns it off). Gemma 4 E2B prompts: 2 to 5% faster
- Activation quantization, gated activations, RMS norms and residual adds of a batch run on every thread. RMS norms sum their squares in f64 over eight lanes in a fixed order (it was one running sum), the same on every CPU
- `cargo run -p tubali-core --example gbench` times one batch matrix product; `bench/vs_llama.sh` compares whole models with llama-bench, taking turns
- Prompts: VNNI and AVX2 batch kernels for the K-quants that unpack each block once for many tokens, and flash-style attention. Granite reads prompts at 314 to 338 tokens/s on 2 vCPUs (llama.cpp 162 to 171 by default, 246 to 334 with repacking off)
- One arithmetic for the K-quants on every path (scalar, AVX2, VNNI, NEON): each block's exact integer sums, then the same float steps. Batches and single tokens, and x86 and ARM, give the same bits
- Speculative decoding with a draft model (`--model-draft`, `engine.model_draft`): a small model of the same family proposes tokens and the model checks them in one step. It shares the model's threads, stops when unsure (`--draft-p-min`), and drafts only as much as its measured cost and keep rate pay for. Greedy output is identical with and without it
- Q5_0 (which Gemma 3 files use for tensors whose width is not a multiple of 256) gets AVX2, VNNI and NEON kernels, single and batched; it was scalar
- ARM64: NEON kernels for the common formats (with the dot-product instructions when present), attention and activations. A Q4_K_M model gives the same logits bit for bit on ARM as on x86. CI tests on ARM runners; releases get an ARM64 binary
- Float weights (F32, F16, BF16: the routers of most mixture-of-experts files) now take the same lanes and order on every CPU, and the router softmax, gates and softcap use exp and tanh built from basic arithmetic, so mixture-of-experts models with float routers (Qwen2-MoE, Qwen3.5) also give the same bits on ARM as on x86

Server
- Prompt caching: a tenant's finished requests keep their KV, and a new request that starts the same way (a system prompt, earlier turns of a chat) skips that part. Entries never cross tenants. `prompt_cache` (default 32 entries), `usage.prompt_tokens_details.cached_tokens`
- Structured output: `response_format` (`json_object`, `json_schema`), `json_schema` and GBNF `grammar`, enforced while sampling
- Tool calling: `tools`, `tool_choice` (`auto`, `none`, `required`, a named function) and `parallel_tool_calls`, in the format the model was trained on (Hermes, Granite, Mistral, Llama 3, gpt-oss, Muse) or, for templates without tools, a generic JSON format held by a grammar
- Reasoning goes to `reasoning_content`: `<think>` blocks, gpt-oss's analysis channel and Muse messages to `self`. `reasoning_format: "none"` keeps it in the text; `reasoning_effort` and `chat_template_kwargs` reach the template
- `/v1/embeddings` (mean, last-token and CLS pooling, `dimensions`, base64) and `/v1/rerank` (classifier heads, rerank templates, or a yes/no judge prompt)
- 8-bit KV cache (`--kv-type q8`, `engine.kv_type`): about half the memory per token
- gpt-oss's tokenizer (o200k) and chat format (harmony)

Generation
- Guessing ahead (speculative decoding from earlier text): when the last 3 or 4 tokens appeared before, what followed them is guessed and checked in the same step. Greedy output is identical; sampling keeps its distribution. The engine times steps by size and guesses only as many tokens as pay off, and it learns how often guesses would be kept even while not guessing. On Granite in memory: 3 to 5% faster on a rewrite or JSON extraction, unchanged on free text. Each guessed token brings its own experts on a mixture-of-experts model; before the prefetching below made each step faster, the same guesses gave 17% and 21%
- `--draft` and `--draft-min-ngram` for `tubali run`, `bench` and `serve`; `draft` and `draft_min_ngram` in the `[engine]` config
- `bench/guess.sh` measures guessing ahead on and off
- Weights are prefetched in software, 4 KiB ahead, when one or two tokens are computed at a time (generation). The hardware prefetcher stops at every 4 KiB page, so the kernels used to wait on memory for much of each row. Granite on 2 vCPUs now generates 68 to 73 tokens/s with everything in memory, up from 37 (llama.cpp on the same machine: 38 to 44); 56 instead of 34.5 in 600 MiB; 15.4 instead of 12.4 in 200 MiB. `TUBALI_PREFETCH_BYTES` sets the distance (0 turns it off)
- The batch kernels prefetch too: Granite serves 4 requests at once at 89 tokens/s instead of 79, and 16 at 120 instead of 111
- `bench/limit.sh`: `ENGINES=tubali` skips llama.cpp
- `examples/gemvbench.rs` times one-row products on weights streamed from memory

## 0.1.0 (25 December 2026)

First public version.

- Engine: GGUF models (Llama, Mistral, Mixtral, Qwen2, Qwen3, Qwen2-MoE, Qwen3-MoE, OLMoE, Granite, Granite MoE), F32 to Q2_K formats, AVX2 and AVX-512 kernels, tiled batch kernels with bit-identical results
- Memory engine: hard memory budget, experts streamed from SSD with direct I/O into a fixed cache, next-layer prediction, LRU, LFU and CRF eviction, adaptive mode driven by memory and I/O pressure
- Server: OpenAI-compatible chat and completions with streaming, per-customer keys, weighted fair scheduling with continuous batching, rate limits, monthly quotas, usage log, Prometheus metrics
- Customers added, changed and removed while the server runs (admin API, saved to a file), gateway mode for platforms that keep their own keys (service key plus `X-Tubali-Tenant`, optional automatic creation with default limits), and a pageable usage log for billing
- Reading ahead that learns how far to trust itself: the routers of the next 3 layers guess coming experts, the engine counts how often each guess (by rank and distance) is right for experts not in memory, and reads ahead only those with at least an 80% chance of being needed. On Granite in 560 MiB on a slow disk this nearly doubled generation speed (8.6 to 16.3 tokens/s) by cutting expert reads from 76 to 26 per token
- An expert's three matrices are read in parallel; 3 reader threads take only reads compute is waiting for; a queued read ahead moves to the front when compute needs it; experts read ahead during the current token are evicted last
- CRF eviction (use count with a 128-token half-life) is the default: on Granite it reads 11% fewer experts than LRU
- `tools/dread.c` measures a disk's random direct-read speed
- Prebuilt Linux x86-64 binary on each GitHub release (built in the manylinux_2_28 image, so it runs on glibc 2.28 or newer)
- `bench/quick.sh`: one command that downloads Tubali and a model and measures a server (disk, memory, cores, requests at once)
- Routing statistics in `tubali bench` (experts used per layer, share of the busiest tenth); `--feed random` (the default) feeds random tokens like llama-bench
- Tokenizer matching llama.cpp on its reference vocabularies; Jinja chat templates from the model file
- TypeScript SDK
- Benchmarks: inside a memory limit, next to a database, and a 30B-class layout (`tools/make_big_model.py`) in 2 to 4 GiB
