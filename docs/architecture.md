# Architecture

Tubali is a Rust workspace of five crates:

| Crate | What it holds |
|---|---|
| `tubali-core` | GGUF reader, f16/bf16 conversion, quantized kernels (scalar, AVX2, AVX-512 and tiled batch versions), thread pool, Linux helpers (memory, pressure stall information, cgroups, direct I/O, I/O priority) |
| `tubali-tokenizer` | Byte-level BPE and SentencePiece tokenizers built from GGUF metadata |
| `tubali-engine` | Model config, weights, KV cache, expert cache, governor, sampler, the forward pass and the memory plan |
| `tubali-serve` | HTTP API, chat templates, customers (tenants), scheduler, usage metering |
| `tubali` (cli) | `info`, `tokenize`, `template`, `logits`, `run`, `bench`, `serve`, `keygen` |

## Memory plan

At load, the budget (given with `--budget`, or available memory minus `--reserve`) is split into:

- **trunk**: every tensor that is not an expert (attention, router, norms, embeddings, output). Always in memory.
- **KV cache**: `kv_tokens` tokens of f16 keys and values, shared by all running sequences.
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

- One dot product per quantization type (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K): a scalar reference, and AVX2 + FMA + F16C versions ported from ggml. Each is tested against the dequantized reference.
- Activations are quantized per row: to 40-byte Q8 blocks (scale and scaled sum rounded through f16, as ggml does) for the 32-value formats, or to ggml's 292-byte Q8_K blocks for the K formats.
- **Batches.** For three or more activation rows, Q4_K and Q6_K use tiled kernels: each weight block is unpacked once and used for up to 64 rows. AVX-512 versions process two 32-byte chunks per instruction and fold the integer sums back to eight lanes. They perform exactly the arithmetic of the single-row kernels, so the results are bit-identical.
- **Prefetching.** Each task asks for its weights 4 KiB ahead of the row it is computing (`_mm_prefetch`). Generation mostly waits for memory, and the hardware prefetcher stops at every 4 KiB page, so without this the kernels stalled at the start of almost every row; with it, Granite generates at 68 to 73 tokens/s on 2 vCPUs instead of 37. `TUBALI_PREFETCH_BYTES` sets the distance.
- **Batch invariance.** Every (weight row, token) product uses the same arithmetic whatever the batch, and attention, quantization and the expert combination are computed per token. So a request's results do not depend on what else is in its batch. `tools/check_matrix.sh` checks this on every test model.

## Guessing ahead

Generation normally runs one token per step. Answers often repeat earlier text, above all when they copy from the prompt: a corrected paragraph, JSON built from an invoice, edited code. So the engine looks up the last 4 (or 3) tokens in the text so far and, if they appeared before, guesses that what followed them then follows now. The chosen token and up to 8 guesses run in one step, which gives the model's choice after each of them. The engine keeps the guesses up to the first one the model disagrees with, then the model's own choice there.

- **Exact.** With greedy decoding the output is identical to not guessing. With sampling a guess `g` is kept with probability `p(g)`, and otherwise a token is drawn from the distribution with `g` removed, which leaves the distribution of the output unchanged (`sampler.rs` has a test that draws 200,000 times).
- **Only when it pays.** On a dense model a step of a few tokens costs little more than a step of one, because the weights are read once. On a mixture-of-experts model each token picks its own experts: on Granite a step of 2 tokens costs 1.65 times a step of 1, and 4 tokens 2.2 times. The engine times its steps by size and keeps two estimates: how often a first guess is kept, and how often a guess is kept after a kept one. Each step it guesses the number of tokens with the most expected tokens per second, which is often none.
- **Learning without paying.** While not guessing, the engine still looks up what it would have guessed and checks it against the tokens the model picks. So on text that doesn't repeat it stops guessing without wasting steps to find out, and it starts as soon as the text starts repeating.
- **In the server** guesses are made while one request is running. With more, the step already shares the weights between requests.

## Server scheduler

- The engine runs on one thread. Each step builds one batch: one token for every request that is generating, then pieces of prompts (`prefill_chunk` tokens) for requests still reading theirs, up to `max_batch` tokens.
- When the batch is full, customers are served in order of *virtual time*: tokens processed divided by their weight. A customer that was idle rejoins level with the busiest active one, so it cannot bank credit while away.
- KV memory is reserved per request (prompt plus `max_tokens`); a request waits while the KV cache is full.
- Metering splits each step's time and expert disk reads between the requests in it, by tokens.

## Tokenizer and chat templates

The tokenizer reproduces llama.cpp's: pre-tokenizer regular expressions per model family, BPE merges by rank, SentencePiece merges by score with byte fallback, and special tokens split out first. It matches llama.cpp on 460 reference cases across 10 vocabularies. Chat templates are the Jinja templates stored in GGUF files, rendered with minijinja the way Hugging Face renders them (trim and strip blocks, Python string methods, `raise_exception`, `strftime_now`). Templates that refuse a system message get it folded into the first user message, as llama.cpp does. 81 of the 89 templates in llama.cpp's collection render; the rest are text-to-speech templates and a few that need inputs a chat request does not have.
