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
- Reader threads (8 by default, low I/O priority) read experts with `O_DIRECT`. Filesystems without direct I/O fall back to buffered reads followed by `POSIX_FADV_DONTNEED`. Optional token buckets cap all reads (`io_rate`) or prefetch reads alone (`prefetch_rate`).
- Eviction: LRU, LFU or CRF (frequency with exponential decay).
- A layer pins the slots it uses. It computes in waves: as each expert lands, its tokens run through it. Expert outputs are combined in a fixed order, so streaming gives bit-identical results to holding everything in memory, whatever order the reads finish in.
- **Prefetching.** Once a layer holds its slots, the next layer's router is applied to the current hidden state (normalized with the next layer's norm weights). The experts it ranks highest are read while the current layer computes. On Granite 3.1 1B-A400M this predicts 96% of the experts each layer turns out to need. Slots holding prefetched experts not yet used are capped at half the cache, so prefetching cannot starve the reads the current layer is waiting for.

## Governor

With `adaptive` on, a thread checks every 500 ms: available memory, the cgroup's limit and usage (page cache that can be reclaimed is not counted), and the kernel's memory and I/O pressure. When memory runs short it disables expert slots and returns their memory with `MADV_DONTNEED`; under I/O pressure it slows prefetching; after several calm checks it grows back.

## Kernels

- One dot product per quantization type (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K): a scalar reference, and AVX2 + FMA + F16C versions ported from ggml. Each is tested against the dequantized reference.
- Activations are quantized per row: to 40-byte Q8 blocks (scale and scaled sum rounded through f16, as ggml does) for the 32-value formats, or to ggml's 292-byte Q8_K blocks for the K formats.
- **Batches.** For three or more activation rows, Q4_K and Q6_K use tiled kernels: each weight block is unpacked once and used for up to 64 rows. AVX-512 versions process two 32-byte chunks per instruction and fold the integer sums back to eight lanes. They perform exactly the arithmetic of the single-row kernels, so the results are bit-identical.
- **Batch invariance.** Every (weight row, token) product uses the same arithmetic whatever the batch, and attention, quantization and the expert combination are computed per token. So a request's results do not depend on what else is in its batch. `tools/check_matrix.sh` checks this on every test model.

## Server scheduler

- The engine runs on one thread. Each step builds one batch: one token for every request that is generating, then pieces of prompts (`prefill_chunk` tokens) for requests still reading theirs, up to `max_batch` tokens.
- When the batch is full, customers are served in order of *virtual time*: tokens processed divided by their weight. A customer that was idle rejoins level with the busiest active one, so it cannot bank credit while away.
- KV memory is reserved per request (prompt plus `max_tokens`); a request waits while the KV cache is full.
- Metering splits each step's time and expert disk reads between the requests in it, by tokens.

## Tokenizer and chat templates

The tokenizer reproduces llama.cpp's: pre-tokenizer regular expressions per model family, BPE merges by rank, SentencePiece merges by score with byte fallback, and special tokens split out first. It matches llama.cpp on 460 reference cases across 10 vocabularies. Chat templates are the Jinja templates stored in GGUF files, rendered with minijinja the way Hugging Face renders them (trim and strip blocks, Python string methods, `raise_exception`, `strftime_now`). Templates that refuse a system message get it folded into the first user message, as llama.cpp does. 81 of the 89 templates in llama.cpp's collection render; the rest are text-to-speech templates and a few that need inputs a chat request does not have.
