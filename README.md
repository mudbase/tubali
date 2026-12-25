# Tubali

Run mixture-of-experts language models on ordinary CPU servers, next to your database, inside a hard memory limit.

Tubali is an inference engine and multi-customer server written in Rust. It keeps the always-used part of a model (attention, router, embeddings) in memory and streams the experts from SSD into a cache of fixed size. A model runs in a fraction of its file size, and the memory it uses never grows past the budget you give it, so the database and API on the same machine keep their memory.

One server process serves many customers: each gets API keys, a fair share of the model, rate limits, quotas and a usage record you can bill from.

Tubali is built by [Mudbase](https://www.mudbase.dev/?utm_source=github&utm_medium=oss&utm_campaign=tubali), and it is going into the Mudbase backend so apps get private AI on the same server as their data. Want an app with AI, without running servers? [Build it in Mudbase Studio](https://studio.mudbase.dev/?utm_source=github&utm_medium=oss&utm_campaign=tubali).

## Results

Machine: cloud VM with 2 vCPUs (Intel Xeon, AVX-512), 7.8 GB RAM, virtual NVMe disk (about 2.3 GB/s). Model: IBM Granite 3.1 1B-A400M Instruct, Q4_K_M, 784 MiB file. llama.cpp built from source the same day. Each engine runs alone inside a cgroup memory limit (`bench/limit.sh`), page cache emptied before each run.

### Inside a memory limit (generation, tokens/s)

| memory limit | llama.cpp (mmap) | llama.cpp (mmap, no repack) | llama.cpp (no mmap) | Tubali |
|---|---|---|---|---|
| 1200 MiB | 38.6 | 36.4 | 42.0 | 32.9 (all in RAM) |
| 600 MiB | killed | 14.4 | killed | 15.8 |
| 400 MiB | killed | 5.1 | killed | 11.4 |
| 300 MiB | killed | 2.9 | killed | 10.0 |
| 200 MiB | killed | 2.5 | killed | 9.4 |
| 170 MiB | killed | 2.6 | killed | 10.8 |

llama.cpp's default mode copies weights into its own memory, so below the model's size the kernel kills it. With repacking off it survives on the page cache, but reads the model from disk again and again. Tubali keeps going at 22% of the model's size: it plans the memory up front, reads experts with direct I/O into a fixed cache, and predicts the next layer's experts from the current layer (on Granite it predicts 96% of the experts each layer turns out to need).

### Next to a database

A 490 MB SQLite database answering random lookups, plus an engine generating text, in one 1200 MiB box (`bench/cotenant.sh`). The database and the engine each get their own CPU, so only memory and disk are shared. Medians of three runs:

| | lookup p50 | p99 | p99.9 | lookups/s | database disk reads | engine speed |
|---|---|---|---|---|---|---|
| database alone | 6 µs | 14 µs | 30 µs | 131,800 | 0 MiB | |
| with llama.cpp (mmap) | 12 µs | 156 µs | 371 µs | 28,600 | 836 MiB | 15.4 tok/s |
| with llama.cpp (mmap, no repack) | 9 µs | 131 µs | 286 µs | 49,400 | 588 MiB | 14.7 tok/s |
| with Tubali (560 MiB budget) | 8 µs | 25 µs | 42 µs | 101,400 | 0 MiB | 14.9 tok/s |

With llama.cpp the database's data is pushed out of memory and its slowest lookups get about 10 times slower. With Tubali the database keeps its memory, at the same generation speed.

### Correctness

- Logits match llama.cpp on 8 architectures and 8 quantization types (`tools/check_matrix.sh`). On the real Granite model in F32, the mean KL divergence from llama.cpp is 0.00000 and the top token agrees 100% of the time.
- Streaming experts from disk gives bit-identical results to holding the whole model in memory.
- Results are batch-invariant: a request's numbers are bit-identical whether it runs alone or batched with other customers' requests. The batch kernels unpack each weight block once for many tokens and still do exactly the arithmetic of the single-token kernels.

### Speed with everything in memory

Prompt reading on 2 threads: about 120 to 135 tokens/s against llama.cpp's 150 to 157 on this machine (llama.cpp uses AVX-512 VNNI kernels here). Generation: 29 against 31 tokens/s.

## Quick start

```sh
cargo build --release
T=./target/release/tubali

$T info model.gguf --budget 1G             # will it fit, and how
$T run model.gguf -p "Hello" --budget 1G   # generate text within 1 GiB
$T bench model.gguf --budget 400M --json   # speed, memory and cache statistics
$T serve model.gguf                        # OpenAI-compatible API on 127.0.0.1:8080, no keys
```

## Serving many customers

```sh
$T keygen acme          # prints a key for the customer and the line for the config
$T serve --config server.toml
```

```toml
[server]
listen = "0.0.0.0:8080"
model = "granite-3.1-1b-a400m-instruct-Q4_K_M.gguf"
admin_key = "sha256:..."        # for /admin and /metrics
usage_log = "usage.jsonl"       # one line per finished request
max_context = 4096              # tokens per request, prompt and completion

[engine]
threads = 4
budget = "2G"                   # hard ceiling for weights, KV cache and expert cache
kv_tokens = 16384               # KV cache shared by all running requests
adaptive = true                 # give memory back when the machine is short of it

[[tenant]]
id = "acme"
keys = ["sha256:..."]
weight = 2                      # twice the share of a weight-1 customer when busy
max_concurrent = 4
tokens_per_minute = 20000
monthly_tokens = 5000000
max_tokens = 1024
```

Endpoints:

- `POST /v1/chat/completions`, `POST /v1/completions`: OpenAI format, streaming with `"stream": true`. The chat template comes from the model file (Jinja, as Hugging Face renders it).
- `GET /v1/models`, `GET /v1/usage` (the caller's own usage and limits), `GET /health`.
- `GET /admin/usage`, `GET /admin/status`, `GET /metrics` (Prometheus), with the admin key.

Keys are stored only as SHA-256 digests. Requests over a limit get `429` with `Retry-After`; a used-up quota gets `429 insufficient_quota`. When a client disconnects, its request stops.

Scheduling: all running requests share each step of the model (continuous batching). When the step is full, customers are served in order of tokens already processed divided by their weight, so one customer sending many requests cannot starve another. Long prompts are read in pieces so other customers keep getting tokens.

Metering: each step's time and disk reads are split between the requests in it by tokens. Every finished request writes a line like this to the usage log:

```json
{"ts":1798197321,"tenant":"acme","request_id":"chatcmpl-...","model":"granite-3.1-1b-a400m","prompt_tokens":48,"completion_tokens":3,"finish_reason":"stop","queue_ms":0,"time_to_first_token_ms":846,"total_ms":917,"compute_ms":916,"disk_read_bytes":0}
```

Monthly quotas are rebuilt from the log at startup.

## TypeScript

```ts
import { Tubali } from "@mudbase/tubali";

const ai = new Tubali({ baseURL: "http://127.0.0.1:8080", apiKey: process.env.TUBALI_KEY });
const r = await ai.chat({ messages: [{ role: "user", content: "Hello" }], max_tokens: 64 });
for await (const piece of ai.chatStream({ messages: [{ role: "user", content: "Count to 5" }] })) {
  process.stdout.write(piece.text);
}
console.log(await ai.usage());
```

No dependencies; Node 18+, Deno, Bun and browsers. Retries `429` and `503` as the server asks. The official OpenAI SDKs work too.

## How it works

- **Memory plan.** At load, the budget is split into the trunk (always resident), KV cache, buffers and expert slots. If the model fits, everything is loaded; if not, experts stream. On a tight budget the batch size shrinks to free room for experts. The plan is printed and reported by `/admin/status`.
- **Expert cache.** A fixed number of slots in one anonymous memory region. Experts are read with `O_DIRECT` (no page cache) by a pool of reader threads with low I/O priority, optional rate limits, and LRU, LFU or CRF eviction. Computation starts on each expert as soon as it arrives.
- **Prefetching.** After a layer's experts are in place, the router of the next layer is applied to the current hidden state to guess which experts come next, and those are read while the current layer computes.
- **Adaptive mode.** A governor watches available memory and the kernel's pressure-stall information. Under memory pressure it gives expert slots back; under I/O pressure it slows prefetching.
- **Kernels.** AVX2 and AVX-512 versions of ggml's quantized dot products (Q4_0 to Q8_0, Q2_K to Q6_K, F16, BF16, F32), with tiled versions for batches. Scalar versions run anywhere.
- **Tokenizer.** Byte-level BPE and SentencePiece, matching llama.cpp token for token on its reference vocabularies.

## Supported models

Architectures: Llama, Mistral, Mixtral, Qwen2, Qwen3, Qwen2-MoE, Qwen3-MoE, OLMoE, Granite, Granite MoE (GGUF files). Streaming needs a mixture-of-experts model; dense models run in memory.

Not yet: GPUs, IQ quantization types, DeepSeek's attention (MLA), hybrid models such as Qwen3-Next, RoPE scaling (YaRN), speculative decoding, Windows and macOS builds.

## Tests and benchmarks

```sh
cargo test --release                 # kernels, quantizers, tokenizer (460 reference cases), server
tools/check_matrix.sh                # every test model against llama.cpp, plus streaming and batch checks
bench/limit.sh MODEL 400             # each engine inside a 400 MiB memory limit
bench/make_db.py                     # the 490 MB SQLite database for the next line
bench/cotenant.sh MODEL 1200 560     # a database and an engine sharing 1200 MiB
TUBALI_PROFILE=1 $T bench MODEL      # time spent in each part of the model
```

`bench/limit.sh` and `bench/cotenant.sh` set cgroup (v1) memory limits and empty the page cache: run them as root on a test machine, with llama.cpp's `llama-bench` on the PATH. The tokenizer and chat-template tests use llama.cpp's reference files when `TUBALI_VOCAB_DIR` and `TUBALI_TEMPLATE_DIR` point at them, and skip otherwise.

## Docs

- [Architecture](docs/architecture.md): memory plan, expert cache, prefetching, kernels, batch invariance
- [Server](docs/server.md): configuration, endpoints, scheduling, limits and metering
- [Benchmarks](docs/benchmarks.md): every number above, how it was measured and how to reproduce it
- [Examples](examples/): the TypeScript SDK, the OpenAI Python client, a multi-customer config

## Use it with Mudbase

[Mudbase](https://www.mudbase.dev/?utm_source=github&utm_medium=oss&utm_campaign=tubali) is a backend for apps (database, auth, storage, functions and payments in one place) and [Mudbase Studio](https://studio.mudbase.dev/?utm_source=github&utm_medium=oss&utm_campaign=tubali) builds those apps from a description. We are building Tubali into the backend, so every project can call a private model that runs next to its database and is metered like the rest of the platform. Until then, any app Studio builds can call your own Tubali server with the SDK above.

## Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Security reports: [SECURITY.md](SECURITY.md).

## License

Apache-2.0. The quantized kernels are ports of ggml's (MIT); see THIRD_PARTY_NOTICES.md.
