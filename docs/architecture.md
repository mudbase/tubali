# Architecture

Tubali is a Rust workspace of six crates:

| Crate | What it holds |
|---|---|
| `tubali-core` | GGUF reader, f16/bf16 conversion, quantized kernels (scalar, AVX2, AVX-512, VNNI, NEON and batch versions), thread pool, Linux helpers (memory, pressure stall information, cgroups, direct I/O, I/O priority) |
| `tubali-tokenizer` | Byte-level BPE and SentencePiece tokenizers built from GGUF metadata |
| `tubali-engine` | Model config, weights, rope, attention, KV cache, expert cache, governor, sampler, draft models, the forward pass and the memory plan |
| `tubali-serve` | HTTP API, chat templates, grammars and JSON schemas, tool calls, reasoning, prompt cache, customers (tenants), scheduler, usage metering |
| `tubali-license` | Ed25519-signed licence files for the paid editions, checked offline (docs/licence.md) |
| `tubali` (cli) | `info`, `tokenize`, `template`, `logits`, `run`, `bench`, `serve`, `keygen`, `license` |

## Memory plan

At load, the budget (given with `--budget`, or available memory minus `--reserve`) is split into:

- **trunk**: every tensor that is not an expert (attention, router, norms, embeddings, output). Always in memory.
- **KV cache**: `kv_tokens` tokens of keys and values (f16, or 8-bit with `kv_type = "q8"`), shared by all running sequences. Sliding-window layers keep a ring per sequence (see Attention), so when the engine knows how many sequences there can be (one for `run` and `bench`; running plus cached requests in the server) it reserves less for them.
- **buffers**: scratch memory for a batch of `max_batch` tokens.
- **overhead**: tokenizer tables, code, thread stacks and allocator slack (40 MiB plus 48 bytes per vocabulary entry).
- **expert slots**: whatever is left.

If everything fits, the model loads into memory (`Ram` mode). If not, and the model is a mixture of experts, experts stream from disk (`Stream` mode). When the budget leaves fewer than twice the experts one token uses, the batch size halves (down to 16 tokens) to free buffer memory for slots. Dense models must fit. The plan is printed at start and reported by `/admin/status`.

Loading reads the file with buffered I/O and drops what it read from the page cache, so loading a model does not push other programs' files out of memory.

## Expert cache

- One anonymous memory region of `slots × slot_bytes`. A slot holds one expert of one layer: its gate, up and down matrices, each aligned to 4 KiB for direct I/O.
- Reader threads (8 by default, low I/O priority) read experts with `O_DIRECT`. An expert's three matrices are read in parallel by different threads, and 3 threads take only reads that compute is waiting for, so a miss never queues behind reads ahead. Filesystems without direct I/O fall back to buffered reads followed by `POSIX_FADV_DONTNEED`. Optional token buckets cap all reads (`io_rate`) or prefetch reads alone (`prefetch_rate`).
- Eviction: CRF by default (a use count that fades with a half-life of 128 tokens), or LRU or LFU. A layer's experts are used once per token in a fixed cycle, which suits frequency better than recency: on Granite at 560 MiB, CRF reads 11% fewer experts than LRU.
- A layer pins the slots it uses. It computes in waves: as each expert lands, its tokens run through it. Expert outputs are combined in a fixed order, so streaming gives bit-identical results to holding everything in memory, whatever order the reads finish in.

### Reading ahead

At each layer, the routers of the next 3 layers are applied to the current hidden state (normalized with each layer's own norm weights). That ranks the experts those layers will probably choose. The top of the ranking is reliable and the rest is not: on Granite 3.1 1B-A400M, the expert ranked first one layer ahead is chosen 99% of the time, the ninth 30%; three layers ahead, the first four are chosen about 90% of the time.

Reading the whole ranking ahead costs more than it saves. Each wrong guess is a wasted read, and it evicts an expert that may be needed. An earlier version read the top 10 one layer ahead: on Granite at 560 MiB on a slow disk it read three times as many experts as no prefetching did, and generated half as fast.

So the engine learns, while it runs, how often the expert at each rank and distance is then really chosen, counting only experts that were not in memory when predicted (those are what a read ahead acts on, and they are the rarer, harder to predict experts). It reads ahead an expert when that chance is at least 0.8; for a batch of tokens, the chance that any of them wants it. Counting starts once the cache is full, because while it fills, popular, easy to predict experts are not in memory yet. A prefetch made during the current token is the last thing evicted; an unused one from an earlier token, the first. Slots holding prefetched experts not yet used are capped at half the cache.

`tubali bench --json` reports what the predictor learned (`predictor.chance_by_rank`) and how many prefetches each distance made and how many were used (`cache.prefetch_by_distance`).

## Governor

With `adaptive` on, a thread checks every 500 ms: available memory, the cgroup's limit and usage (page cache that can be reclaimed is not counted), and the kernel's memory and I/O pressure. When memory runs short it disables expert slots and returns their memory with `MADV_DONTNEED`; under I/O pressure it slows prefetching; after several calm checks it grows back.

## Kernels

- One dot product per quantization type (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4): a scalar reference, AVX2 + FMA + F16C versions on x86 and NEON versions on ARM (with the dot-product instructions when the CPU has them). Each is tested against the dequantized reference.
- Activations are quantized per row: to 40-byte Q8 blocks (the scale and scaled sum rounded through f16, as ggml does, and the exact sum of the values) for the 32-value formats, or to ggml's 292-byte Q8_K blocks for the K formats and the i-quants.
- **One arithmetic.** Every kernel computes each block's sums as exact integers and then takes the same float steps in the same order. For the 32-value formats (Q4_0, Q5_0, Q8_0, IQ4_NL, MXFP4): `acc = fma(f32(s) * d_w, d_a, acc)`, block after block. For the K-quants, the i-quants and IQ4_XS (weights times activations times sub-block scales, and the minimums times the activation sums): `r = s1 * d_w - s2 * dmin_w` with one fused multiply-add, then `acc += r * d_a` with another. Integer sums come out the same whatever instructions add them up, so the scalar, AVX2, VNNI, AMX and NEON kernels and the batch kernels give the same bits, on any CPU and in any batch. A model gives the same logits on an ARM server as on an x86 one, in every format.
- **Many rows, one token (generation).** The 32-value formats multiply 16 rows at a time (8 with AVX2 only): each row's partial sums go through a transpose-and-add, so one vector ends up holding a block's sum for each of the 16 rows, and the float steps run 16 rows at a time. The next 16 rows are fetched into L2 while the current ones are computed. With VNNI the weights are made unsigned by adding an offset (128 for Q8_0, 8 for Q4_0, 16 for Q5_0, 128 for the table formats) and the offset times the activations' exact sum is taken off afterwards.
- **Packed matrices.** Q8_0 matrices held in memory are laid out when the model loads in groups of 16 rows: per block, the 16 rows' values (plus 128) with 4 values of each row per 64 bytes, then their 16 scales. A group takes exactly the bytes its rows took. One token's 16 row sums then come out of 8 VNNI instructions with no rearranging, each core reads one stream of whole cache lines, and the blocks are AMX tiles as they stand. Embedding lookups read rows back out of the groups. Mapped and streamed weights stay as stored and give the same bits. `TUBALI_NO_PACK=1` turns this off.
- **Batches.** For many activation rows, the K-quants use band kernels laid out like llama.cpp's: 16 activation rows per vector, 8 weight rows per band, weights unpacked once per chunk and multiplied with VNNI (`vpdpbusd`), or with `maddubs` on AVX2-only CPUs (AMD Zen 2 and 3, as on many cloud servers). The 32-value formats unpack 16 rows once and reuse them for every token. The integer sums are exact, so these agree with the single-row kernels bit for bit.
- **AMX.** On Xeons with AMX (4th generation and later) batches of 16 tokens or more use the tile units: one instruction multiplies 16 tokens by 16 weight rows over 64 values. For the 32-value formats each group of 16 weight rows becomes B tiles (decoded and transposed 16 rows at a time, or read as they stand when packed). Linux keeps the tile state off until a process asks (`arch_prctl(ARCH_REQ_XCOMP_PERM)`), which Tubali does at start-up; `TUBALI_NO_AMX=1` turns AMX off.
- **K-quants on AMX** (Q4_K, Q5_K, Q6_K). A tile product sums over a whole tile row, so the sub-block scales have to be inside the weights. Q4_K and Q5_K go in twice, as `q * (scale >> 3)` and `q * (scale & 7)` (both fit in a byte since q < 32), and `s1 = 8 * hi + lo` exactly. Q6_K goes in three times, as `(32 - q)` times each base-8 digit (-4..3) of the negated scale, all signed bytes, and `s = 64 * c2 + 8 * c1 + c0` exactly. The products of the minimums and the activations' 32-value sums are VNNI word products. The activations are the A side: copied once per batch into aligned tiles, because tiles read where the activations are straddle cache lines and load at half speed. The weights are the B side, unpacked 16 rows of one block at a time (a 16x8 dword transpose, nibbles, a 16-bit multiply by the scale digit, which cannot carry across bytes) and used for every token. Three streams run at once: while the tile unit multiplies a pair of token groups, the vector units finish the previous pair's float steps and unpack a slice of the next block. Blocks are walked in ranges small enough for every token's activations in a range to stay in L2, and a row group's running sums stay in a small buffer until it is done; outputs of 8 MiB or more are written past the caches.
- **Float weights in batches** (F32, F16, BF16, such as Gemma 4's per-layer projection) take two rows and six tokens at a time with AVX-512, each result the definition's 32-lane fused multiply-add order and final sum, bit for bit.
- **Prefetching.** Each task asks for its weights ahead of the row it is computing (`_mm_prefetch`): 4 KiB ahead for the row-at-a-time kernels, the next group of 16 rows for the others. Generation mostly waits for memory, and the hardware prefetcher stops at every 4 KiB page, so without this the kernels stalled at the start of almost every row; with it, Granite generates at 68 to 73 tokens/s on 2 vCPUs instead of 37. `TUBALI_PREFETCH_BYTES` sets the distance.
- **Batch invariance.** Every (weight row, token) product uses the same arithmetic whatever the batch, and attention, quantization and the expert combination are computed per token. So a request's results do not depend on what else is in its batch. `tools/check_matrix.sh` checks this on every test model.

## Attention

- Keys are stored transposed in chunks of 16 positions, so one vector load holds a dimension of 16 positions, and the scores of 16 positions take one multiply-add per dimension. Values are stored one row per position.
- Each query walks its chunks with a running maximum, sum and output (the FlashAttention recurrence); nothing the size of the context is stored. Queries sharing a KV head (the heads of a GQA group, and the rows of one sequence in a prompt) share each chunk's loads and conversions, and four queries that see the same keys (the heads of one token) update their outputs together, each value row loaded once for the four. A chunk's scores are only computed for the queries it can reach. The exponential is Cephes' `expf` written with fused multiply-adds, the same in the scalar, AVX2, AVX-512 and NEON code.
- RMS norms sum their squares in f64 over eight lanes (value i into lane i % 8) and add the lanes in a fixed order, the same on every CPU; the norms, residual adds and gated activations of a batch run on every thread.
- A feed-forward block with 16 or more tokens is done in slabs of 256 rows: each thread computes the gate and up outputs for its slab, applies the gated activation and quantizes the result straight into the down projection's input (one Q8_K block, or eight Q8_0 blocks, per token), while the slab is still in cache. The two full outputs are never written to memory; a batch of 512 tokens in Gemma 4 E2B used to write and read back about 150 MB per wide layer for them. Every value goes through the same steps as before, so the bits do not change.
- Attention sinks (gpt-oss) add one learned logit per head to each softmax.
- **Sliding windows.** Gemma 3 slides five layers in six over the last 512 or 1024 positions, gpt-oss every second layer over 128. Such a layer keeps a ring of whole chunks: the window plus the most tokens one step adds, since all of a step's keys are stored before its queries attend. Reading through the ring gives the same values as keeping every position, at a fraction of the memory. A cached prompt (prompt caching) is only reused when its ring still holds the window the new request needs.
- **Rope** is computed as ggml computes it (angles by repeated multiplication, YaRN's blend of interpolated and original frequencies and its magnitude correction, LongRoPE's per-frequency divisors), with a separate table for sliding-window layers when they use a different base. Qwen3.5's interleaved M-RoPE gives text tokens the same position in its first three sections, so it is ordinary rope over the rotated dimensions; pairs in a fourth section turn by position 0.

## Layers that differ (Gemma 4)

Gemma 4's sliding-window layers have small heads with more KV heads (256 wide, 8 KV heads on the 26B-A4B) and its full-attention layers large ones with fewer (512 wide, 2 KV heads), so head counts, head sizes and rotated dimensions are kept per layer, and the KV cache lays each layer out with its own. The full layers take the keys as values (no value matrix), turn only a quarter of each head (the rest has its rope divisor set to 1e30, as llama.cpp's converter writes it), and use their own rope table. The last layers of E2B and E4B keep no KV: each attends over the KV of the last layer of its kind that has some.

E2B and E4B add a slice of a per-layer token embedding to every layer. The table is most of the file (1.9 of E2B's 3.4 GB), and a token needs one 7 KB row of it, so it stays on disk and is read a row at a time.

## Linear attention (Qwen3.5)

Three layers in four of Qwen3.5 (and Qwen3.6, Qwen3.8) are Gated DeltaNet layers. Instead of keys and values for every position, each keeps a state of fixed size per request: one 128 x 128 matrix per value head and the last three inputs of a short convolution. A token's Q, K and V go through the convolution and SiLU; Q and K are L2-normalized; each head's state decays by `exp(g)`, moves toward V along K with strength `beta` (the delta rule), and is read with Q; the output is RMS-normalized and gated by `silu(z)`. The steps follow llama.cpp's CPU code in order. Value heads share key heads in turn, as llama.cpp's converter lays out the files.

- **Memory.** Only the full-attention layers have KV, so the cache grows a quarter as fast as a plain transformer's. The states do not grow, but they are large on large models (about 60 MB per request on the 35B-A3B), so the engine reserves memory for a bounded number of them (`recurrent_seqs`, default 4); more requests wait, and cached prompts make way.
- **Prompt caching.** A recurrent state cannot go back to an earlier position, so a cached request can only be resumed at a point where its state was saved. The server saves two per request where a later prompt is likely to part from this one: before the second message (a new question after the same system prompt) and before the reply's header (the next turn of the chat, whose earlier replies come back without their reasoning, or the same prompt again). It reads the prompt in pieces that end at those points. The end of the request is always a resume point too.
- **Same bits everywhere.** The gates use `exp` and `ln` built from basic arithmetic, the delta rule sums in a fixed eight-lane order with no fused multiply-adds, and SiLU uses the shared vector kernels, so ARM and x86 give the same logits.
- Guessing ahead and draft models need to undo rejected tokens, which a recurrent state cannot do without a saved copy; they are off for these models until multi-token prediction drafting brings rollback.

## Guessing ahead

Generation normally runs one token per step. Answers often repeat earlier text, above all when they copy from the prompt: a corrected paragraph, JSON built from an invoice, edited code. So the engine looks up the last 4 (or 3) tokens in the text so far and, if they appeared before, guesses that what followed them then follows now. The chosen token and up to 8 guesses run in one step, which gives the model's choice after each of them. The engine keeps the guesses up to the first one the model disagrees with, then the model's own choice there.

- **Exact.** With greedy decoding the output is identical to not guessing. With sampling a guess `g` is kept with probability `p(g)`, and otherwise a token is drawn from the distribution with `g` removed, which leaves the distribution of the output unchanged (`sampler.rs` has a test that draws 200,000 times).
- **Only when it pays.** On a dense model a step of a few tokens costs little more than a step of one, because the weights are read once. On a mixture-of-experts model each token picks its own experts: on Granite a step of 2 tokens costs 1.65 times a step of 1, and 4 tokens 2.2 times. The engine times its steps by size and keeps two estimates: how often a first guess is kept, and how often a guess is kept after a kept one. Each step it guesses the number of tokens with the most expected tokens per second, which is often none.
- **Learning without paying.** While not guessing, the engine still looks up what it would have guessed and checks it against the tokens the model picks. So on text that doesn't repeat it stops guessing without wasting steps to find out, and it starts as soon as the text starts repeating.
- **In the server** guesses are made while one request is running. With more, the step already shares the weights between requests.
- **Draft models.** With `--model-draft` (or `model_draft` in the config), a small model of the same family makes the guesses instead of the lookup. It runs on the model's threads, keeps its own sequence in step with the text (dropping what the model rejected and reading what it added), stops a draft when its best token is less likely than `draft_p_min`, and counts its own cost per token, so the planner weighs a draft model's steps against the tokens they save.

## Server scheduler

- The engine runs on one thread. Each step builds one batch: one token for every request that is generating, then pieces of prompts (`prefill_chunk` tokens) for requests still reading theirs, up to `max_batch` tokens.
- When the batch is full, customers are served in order of *virtual time*: tokens processed divided by their weight. A customer that was idle rejoins level with the busiest active one, so it cannot bank credit while away.
- KV memory is reserved per request (prompt plus `max_tokens`); a request waits while the KV cache is full.
- Metering splits each step's time and expert disk reads between the requests in it, by tokens.

## Tokenizer and chat templates

The tokenizer reproduces llama.cpp's: pre-tokenizer regular expressions per model family, BPE merges by rank, SentencePiece merges by score with byte fallback, and special tokens split out first. It matches llama.cpp on every case of llama.cpp's reference vocabulary tests it supports (650 cases across 13 vocabularies, run by `cargo test` when a llama.cpp checkout is next to the repository), and the o200k pre-tokenizer (gpt-oss, Muse Glimmer) matches tiktoken's pattern. Chat templates are the Jinja templates stored in GGUF files, rendered with minijinja the way Hugging Face renders them (trim and strip blocks, Python string methods, `raise_exception`, `strftime_now`). Templates that refuse a system message get it folded into the first user message, as llama.cpp does. 81 of the 89 templates in llama.cpp's collection render; the rest are text-to-speech templates and a few that need inputs a chat request does not have.

Replies are split after generation, while streaming: reasoning (`<think>` blocks, gpt-oss's analysis channel) goes to `reasoning_content`, and tool calls are read in the model's own format. Grammars (GBNF, and JSON schemas compiled to GBNF) constrain sampling: the sampler tries the top candidates against the grammar first and masks the whole vocabulary only when none fits.
