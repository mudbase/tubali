# Tubali

[![CI](https://github.com/mudbase/tubali/actions/workflows/ci.yml/badge.svg)](https://github.com/mudbase/tubali/actions/workflows/ci.yml) [![Release](https://img.shields.io/github/v/release/mudbase/tubali)](https://github.com/mudbase/tubali/releases/latest) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE) [![Discussions](https://img.shields.io/github/discussions/mudbase/tubali)](https://github.com/mudbase/tubali/discussions)

Run mixture-of-experts language models on ordinary CPU servers, next to your database, inside a hard memory limit.

Tubali is an inference engine and multi-customer server written in Rust. It keeps the always-used part of a model (attention, router, embeddings) in memory and streams the experts from SSD into a cache of fixed size. A model runs in a fraction of its file size, and the memory it uses never grows past the budget you give it, so the database and API on the same machine keep their memory.

One server process serves many customers: each gets API keys, a fair share of the model, rate limits, quotas and a usage record you can bill from. A platform can run it behind its own backend, adding and changing customers while it runs ([gateway mode](docs/gateway.md)).

Tubali is built by [Mudbase](https://www.mudbase.dev/?utm_source=github&utm_medium=oss&utm_campaign=tubali), and it is going into the Mudbase backend so apps get private AI on the same server as their data. Want an app with AI, without running servers? [Build it in Mudbase Studio](https://studio.mudbase.dev/?utm_source=github&utm_medium=oss&utm_campaign=tubali).

## Results

On a 2-vCPU cloud VM with 8 GB of RAM, against llama.cpp built the same day, both fed the same random tokens. The 30B-class and database results come from version 0.1.0; the rest from the current code. Full tables, method and caveats: [docs/benchmarks.md](docs/benchmarks.md).

**A real 21B model in 4 GiB.** gpt-oss-20b (a 12.1 GB file, 32 experts per layer, 4 used per token) inside a hard 4 GiB limit on the same VM: Tubali generates 2.1 tokens/s and reads prompts at 7.3. llama.cpp's default mode won't load it; with repacking off it manages 0.95 and 3.8, reading 2.3 times as much from disk. Tubali also runs it in 3 GiB, at 0.5 tokens/s. The VM's disk was slow that day (well under 1 GB/s), so both engines would be faster on a normal NVMe drive.

**A 30B-class model in 2 GiB.** A file with Qwen3-30B-A3B's layout (30.5B parameters, 17.3 GiB) generates 2.1 to 2.6 tokens/s inside a 2 GiB memory limit, and 3.0 to 5.2 inside 4 GiB, depending on how evenly tokens spread across experts. llama.cpp's default mode won't load it in either; with repacking off it manages 0.6 tokens/s in 2 GiB and 1.0 to 3.5 in 4 GiB, reading 2 to 7 times as much from disk.

**Faster generation.** With everything in memory, Tubali generates IBM Granite 3.1 1B-A400M at 68 to 73 tokens/s on 2 vCPUs, where llama.cpp manages 38 to 44. Generation on a CPU mostly waits for memory, so Tubali asks for each matrix's weights 4 KiB ahead of the row it is computing.

**Dense models from Hugging Face.** Two cores of the same VM (an Intel Xeon with AMX), everything in memory, a 512-token prompt and 128 generated tokens, tokens per second, the best of runs taken in turns with llama.cpp (26 December 2026; this VM's speed moves with its host's load, so both engines were run in turns):

| model | prompt: Tubali | llama.cpp | generation: Tubali | llama.cpp |
|---|---|---|---|---|
| Qwen3 0.6B Q8_0 | **433** | 321 | 35.4 | 35.8 |
| Qwen3.5 0.8B Q8_0 | **282** (300 at batch 512) | 173 | **27.5** | 25.8 |
| Gemma 3 1B Q4_K_M | **292** (352 at batch 512) | 103 | **22.7** | 14.9 |
| Gemma 4 E2B Q4_K_M | 212 (233 at batch 512)* | 232 | **9.7** | 7.7 |
| Qwen3 4B Q4_K_M | **124** | 49 | **6.1** | 5.0 |
| Phi-4-mini Q4_K_M | **139** | 55 | **6.0** | 4.9 |

\* Before 31 December's change below: Gemma 4 E2B prompts are now about 1.5 times llama.cpp's.

Prompts use the Xeon's AMX tile units (16 tokens times 16 weight rows per instruction) for Q8_0, Q4_0, Q5_0, IQ4_NL, MXFP4, Q4_K, Q5_K and Q6_K, and feed-forward blocks keep their intermediate results in cache; generation reads Q8_0 weights laid out at load time so each core streams whole cache lines. Tubali passes 256 prompt tokens at a time by default (`--batch 512` is llama.cpp's default). Generation on the smallest model is even.

**Gemma 4 E2B, now ahead.** Its last 20 layers read keys and values from earlier layers and store none, so from the first of them on Tubali runs only the tokens whose output is wanted, with the same logits bit for bit (llama.cpp does this too). On 31 December 2026, on two cores of a Xeon with AVX-512 VNNI and no AMX, both engines built for that CPU and run in turns three times: prompts 233 to 237 tokens/s against llama.cpp's 155 to 157, generation 8.7 to 8.9 against 7.6 to 8.0. With both engines limited to AVX2, as on AMD Zen 3 and most desktops: 115 to 170 against 65 to 129 (the host was busy). The table above is from before the change.

**A small model in a fraction of its size.** Granite (784 MiB) generates 56 tokens/s in 600 MiB and 15.4 in 200 MiB, a quarter of its size. In the same memory llama.cpp's default mode is killed and its no-repack mode manages 20.1 and 3.1. On a disk four times slower, Tubali still leads: 27.3 to 12.1 and 3.9 to 1.2.

**Next to a database.** A 490 MB SQLite database and an engine sharing a 1200 MiB box, fast disk, medians of three runs:

| | lookup p50 | p99 | p99.9 | lookups/s | database disk reads | engine speed |
|---|---|---|---|---|---|---|
| database alone | 6 µs | 18 µs | 28 µs | 134,200 | 0 MiB | |
| with llama.cpp (mmap) | 10 µs | 185 µs | 404 µs | 23,700 | 681 MiB | 18.6 tok/s |
| with llama.cpp (no repack) | 7 µs | 156 µs | 286 µs | 49,600 | 510 MiB | 16.8 tok/s |
| with Tubali (560 MiB budget) | 6 µs | 14 µs | 28 µs | 134,500 | 0 MiB | **20.4 tok/s** |

With llama.cpp the kernel pushes the database's data out of memory to make room for the model: the slowest lookups get 10 to 14 times slower and the database answers 18% to 37% as many. Tubali never goes past its budget and reads experts without the page cache, so the database runs as if alone, and Tubali still generates faster. On a slow disk (0.8 GB/s), next to Tubali the database keeps 90% of its throughput, and both engines generate at 15 to 18 tokens/s.

**Correctness.**

- Logits match llama.cpp on 15 architectures and 20 quantization types, from F32 down to IQ1_S (`tools/check_matrix.sh`). On the real Granite model in F32, the mean KL divergence from llama.cpp is 0.00000 and the top token agrees 100% of the time; on real Qwen3.5, Gemma 4, Gemma 3 and Phi-4-mini files the differences are the size of llama.cpp's own between its two attention paths.
- Streaming experts from disk gives bit-identical results to holding the whole model in memory.
- Results are batch-invariant: a request's numbers are bit-identical whether it runs alone or batched with other customers' requests. The batch kernels unpack each weight block once for many tokens and still do exactly the arithmetic of the single-token kernels.
- The arithmetic is the same on every CPU, for every format: an x86 server with AMX, one with AVX-512, one with only AVX2 and an ARM server give the same logits bit for bit (mixture-of-experts routers and Qwen3.5's recurrent layers included).

**Prompts** with everything in memory: Tubali reads 314 to 342 tokens/s on Granite (64- and 512-token prompts, version 0.1.0), llama.cpp 162 to 171 by default and 246 to 334 with repacking off.

## Try it on your server

One command downloads Tubali and a small model (0.8 GB), then measures this machine: disk speed, generation speed with the model in memory and with less memory, with fewer cores, and with 1, 4 and 16 requests at once. It takes a few minutes, installs nothing outside `./tubali-bench` and sends nothing anywhere.

```sh
curl -fsSL https://raw.githubusercontent.com/mudbase/tubali/main/bench/quick.sh | bash
curl -fsSL https://raw.githubusercontent.com/mudbase/tubali/main/bench/quick.sh | bash -s -- --model qwen3-30b   # 18.6 GB
```

## Install

Linux on x86-64 or ARM64 (glibc 2.28 or newer: Ubuntu 20.04+, Debian 10+, RHEL and AlmaLinux 8+). One binary for every Intel or AMD CPU, using AVX2 or AVX-512 when the CPU has them, and one for ARM servers and boards (Graviton, Ampere, Raspberry Pi 4/5), using NEON and the dot-product instructions when present.

```sh
curl -fsSL https://github.com/mudbase/tubali/releases/latest/download/tubali-$(uname -m)-linux.tar.gz | tar xz
./tubali/tubali --help
```

Releases have Linux binaries for x86-64 and ARM64. Or build it with a recent stable Rust: `cargo build --release`.

## Quick start

```sh
T=./tubali/tubali    # or ./target/release/tubali

$T info model.gguf --budget 1G             # will it fit, and how
$T run model.gguf -p "Hello" --budget 1G   # ask the model, within 1 GiB
$T bench model.gguf --budget 400M --json   # speed, memory and cache statistics
$T serve model.gguf                        # OpenAI-compatible API on 127.0.0.1:8080, no keys
```

`run` sends the prompt as a chat message when the model has a chat template, which instruct models do, and prints the answer. Add `--think` to let models that can reason do so first (Qwen3's thinking, gpt-oss at medium effort): the reasoning goes to stderr and the answer to stdout. `--raw` continues the prompt as plain text instead.

Models can come straight from Hugging Face: give `owner/repo:QUANT` (or `hf:owner/repo`, `hf:owner/repo/file.gguf`, or a huggingface.co link) wherever a command takes a model file. The GGUF file, every shard of a split one, is downloaded once with curl into `~/.cache/tubali` (or `TUBALI_CACHE`) and later runs use that copy, offline too. Without a quantization Tubali picks Q4_K_M, then Q4_K_S, Q4_0, MXFP4, Q5_K_M, Q8_0 or IQ4_XS. `HF_TOKEN` is sent for gated repositories and `HF_ENDPOINT` picks a mirror. Tubali contacts nothing else: no telemetry, no update checks.

```sh
$T run Qwen/Qwen3-0.6B-GGUF:Q8_0 -p "Why is the sky blue?"
$T serve ggml-org/gpt-oss-20b-GGUF:MXFP4 --budget 4G    # a 21B mixture of experts in 4 GiB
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
budget = "2G"                   # hard ceiling for the whole process (see below)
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

- `POST /v1/chat/completions`, `POST /v1/completions`: OpenAI format, streaming with `"stream": true`. The chat template comes from the model file (Jinja, as Hugging Face renders it). Also:
  - structured output: `response_format` (`json_object` or `json_schema`), a JSON schema or a GBNF grammar, enforced while sampling;
  - tool calling: `tools`, `tool_choice`, `parallel_tool_calls`, in the format the model was trained on;
  - reasoning (`<think>` blocks, gpt-oss's analysis channel, Muse messages to `self`) in `reasoning_content`, apart from the answer;
  - prompt caching: a customer's request that starts like an earlier one (a system prompt, the earlier turns of a chat) skips that part; never across customers.
- `POST /v1/embeddings`, `POST /v1/rerank`: embeddings and reranking, with embedding and reranker models or any chat model.
- `GET /v1/models`, `GET /v1/usage` (the caller's own usage and limits), `GET /health`.
- `GET /admin/usage`, `GET /admin/usage/log` (per-request records for billing), `GET /admin/status`, `GET /metrics` (Prometheus), with the admin key.
- `GET/PUT/DELETE /admin/tenants/{id}` and `/admin/tenants/{id}/keys`: add, change and remove customers and their keys while the server runs; saved to `tenants_file`.

Keys are stored only as SHA-256 digests. Requests over a limit get `429` with `Retry-After`; a used-up quota gets `429 insufficient_quota`. When a client disconnects, its request stops.

Scheduling: all running requests share each step of the model (continuous batching). When the step is full, customers are served in order of tokens already processed divided by their weight, so one customer sending many requests cannot starve another. Long prompts are read in pieces so other customers keep getting tokens.

Metering: each step's time and disk reads are split between the requests in it by tokens. Every finished request writes a line like this to the usage log:

```json
{"ts":1798197321,"tenant":"acme","request_id":"chatcmpl-...","model":"granite-3.1-1b-a400m","prompt_tokens":48,"completion_tokens":3,"finish_reason":"stop","queue_ms":0,"time_to_first_token_ms":846,"total_ms":917,"compute_ms":916,"disk_read_bytes":0}
```

Monthly quotas are rebuilt from the log at startup.

## What the memory limit covers

`--budget` (`budget` in the config file) is a ceiling for the whole process, not only the weights. Inside it:

- the weights kept in memory: the trunk (the parts every token uses) and, when they fit, all the experts;
- the KV cache;
- working buffers;
- the expert cache, when experts stream from SSD;
- the process itself (code, tokenizer tables, model metadata, thread stacks), measured when the model loads.

Tubali splits the budget when the model loads and prints the plan. gpt-oss-20b with `--budget 4G`:

```
budget 4.00 GiB: trunk 1.81 GiB + KV 105.8 MiB + buffers 239.8 MiB + expert cache 1.85 GiB (150 slots of 12.6 MiB, 19.5% of 768 experts)
```

If the trunk, the KV cache, the buffers and the fewest expert slots that work don't fit, it stops at startup and says what is short, instead of running out of memory later.

**KV cache and concurrent requests.** `kv_tokens` tokens of keys and values (`--ctx` for `run`) are set aside when the model loads and shared by every running request. Each request reserves room for its prompt plus `max_tokens` when it starts, and gives it back when it ends. When a new request doesn't fit:

1. prompts kept for prompt caching are dropped first;
2. if there is still no room, the request waits in the queue until a running request finishes. The wait shows as `queue_ms` in the usage log.

More requests at once means more waiting, never more memory. `max_context` is capped at `kv_tokens`, so any one request fits once the others finish. Each customer can have `max_concurrent` requests running and `max_queue` waiting (4 and 32 by default); past that, requests get `429`.

**Room for more context.** The KV cache comes out of the same budget, so a bigger one leaves fewer expert slots: the model reads more from disk and runs slower, but stays inside the limit. gpt-oss-20b with `--budget 4G`:

| KV cache | KV memory | Expert cache |
|---|---|---|
| 4,096 tokens, f16 | 105.8 MiB | 1.85 GiB (150 slots) |
| 16,384 tokens, f16 | 393.8 MiB | 1.57 GiB (127 slots) |
| 16,384 tokens, 8-bit (`kv_type = "q8"`) | 221.5 MiB | 1.74 GiB (141 slots) |

Sliding-window layers (Gemma 3, gpt-oss) keep only their window. Models with linear-attention layers (Qwen3.5) hold a fixed-size state per request instead, reserved for up to `recurrent_seqs` requests at once.

**Watching it.** `/admin/status` reports the plan and the KV memory in use; `/metrics` has `tubali_kv_bytes_used` and `tubali_kv_bytes_limit`.

**Measured.** gpt-oss-20b, a 12.1 GB file, with `--budget 4G` peaked at 3.94 GiB inside a 4 GiB cgroup memory limit ([benchmarks](docs/benchmarks.md)).

**Not covered.** `mode = "mmap"` maps the weights from disk and lets the kernel decide what stays in memory, like llama.cpp's default; `auto`, `ram` and `stream` keep to the budget. Requests waiting in the queue keep their prompts outside the plan: a few bytes a token, small next to the KV cache they will need.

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

- **Memory plan.** At load, the budget is split into the trunk (always resident), KV cache, buffers and expert slots. If the model fits, everything is loaded; if not, experts stream. On a tight budget the batch size shrinks to free room for experts. The plan is printed and reported by `/admin/status` ([what the limit covers](#what-the-memory-limit-covers)).
- **Expert cache.** A fixed number of slots in one anonymous memory region. Experts are read with `O_DIRECT` (no page cache) by a pool of reader threads with low I/O priority, optional rate limits, and LRU, LFU or CRF eviction. Computation starts on each expert as soon as it arrives.
- **Reading ahead.** The routers of the next 3 layers, applied to the current hidden state, guess which experts come next. The engine learns while it runs how often each guess turns out right, and reads ahead only experts likely to be needed, so wrong guesses don't waste the disk or push out experts in use. An expert's three matrices are read in parallel, and a few reader threads are kept for reads compute is waiting on.
- **Guessing ahead.** When the last few tokens appeared earlier in the text, what followed them then is guessed to follow now, and the guesses are checked in the same step as the next token (speculative decoding from earlier text). With `--model-draft`, a small model of the same family makes the guesses instead. Greedy output is identical with and without it, and sampling keeps the same distribution. The engine guesses only as many tokens as pay off on that machine and model, and learns how often guesses would be kept even while not guessing. On a mixture-of-experts model each guessed token brings its own experts, so on Granite the gain is 3 to 5% when the answer copies from the prompt.
- **Adaptive mode.** A governor watches available memory and the kernel's pressure-stall information. Under memory pressure it gives expert slots back; under I/O pressure it slows prefetching.
- **Prefetching.** Weights are requested 4 KiB ahead of the row being computed, because generation mostly waits for memory and the hardware prefetcher stops at every 4 KiB page.
- **Kernels.** Dot products for ggml's formats (F32, F16, BF16, Q4_0 to Q8_0, Q2_K to Q6_K, IQ1_S to IQ4_XS, MXFP4) with AVX2, AVX-512, VNNI and AMX on x86 and NEON on ARM: batch kernels that unpack each weight block once for many tokens, AMX tile kernels for prompts on Xeons, and kernels that multiply 16 rows at once for generation, on Q8_0 matrices laid out for them when the model loads. Every kernel computes each block's exact integer sums and then the same float steps, so the bits never depend on the CPU or the batch.
- **Attention.** FlashAttention-style: keys in chunks of 16 positions with a running softmax, nothing the size of the context ever stored, f16 or 8-bit KV cache. Sliding-window layers (Gemma 3, gpt-oss) keep only a ring of recent positions.
- **Linear attention.** Qwen3.5's Gated DeltaNet layers keep a fixed-size state per request instead of a KV cache, so only one layer in four grows with the context. The state is saved where a chat's next turn is likely to part from the current one, and prompt caching resumes from there.
- **Tokenizer.** Byte-level BPE and SentencePiece, matching llama.cpp token for token on its reference vocabularies.

## Supported models

Architectures: Llama (including Llama 3.1's rope), Mistral, Mixtral, Qwen2, Qwen3, Qwen2-MoE, Qwen3-MoE, Qwen3.5 (also Qwen3.6 and Qwen3.8: the dense 0.8B to 27B models and the 35B-A3B, 122B-A10B and 397B-A17B mixtures of experts), OLMoE, Granite, Granite MoE, Gemma 3, Gemma 4 (E2B, E4B, 12B, 26B-A4B, 31B), Phi-3 and Phi-4, gpt-oss, Muse Glimmer (GGUF files), with RoPE scaling (linear, YaRN, LongRoPE). Formats: F32, F16, BF16, Q4_0 to Q8_0, Q2_K to Q6_K, IQ1_S to IQ4_XS, MXFP4. Streaming needs a mixture-of-experts model; dense models run in memory. Gemma 4 E2B and E4B keep their per-layer embeddings (most of the file) on disk and read a few kilobytes per token: E2B runs in 1.6 GB.

Not yet: GPUs, DeepSeek's attention (MLA), Qwen3-Next, Qwen4, multi-token prediction drafting, vision, Windows and macOS builds.

## Tests and benchmarks

```sh
cargo test --release                 # kernels, quantizers, tokenizer (460 reference cases), server
tools/make_model.py --arch gpt-oss --out t-gpt-oss-f32.gguf   # small random models of each architecture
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
- [Running Tubali behind your backend](docs/gateway.md): service keys, tenants added at run time, billing from the usage log
- [Benchmarks](docs/benchmarks.md): every number above, how it was measured and how to reproduce it
- [Licence files](docs/licence.md): how paid editions are checked on the server, and the file format
- [Examples](examples/): the TypeScript SDK, the OpenAI Python client, a multi-customer config

## Use it with Mudbase

[Mudbase](https://www.mudbase.dev/?utm_source=github&utm_medium=oss&utm_campaign=tubali) is a backend for apps (database, auth, storage, functions and payments in one place) and [Mudbase Studio](https://studio.mudbase.dev/?utm_source=github&utm_medium=oss&utm_campaign=tubali) builds those apps from a description. We are building Tubali into the backend, so every project can call a private model that runs next to its database and is metered like the rest of the platform. Until then, any app Studio builds can call your own Tubali server with the SDK above.

## Contributing

The quickest way to help takes one command and no Rust: run the benchmark on your machine and post what it prints in [Share your numbers](https://github.com/mudbase/tubali/discussions/9). Results from AMD, ARM boards and older Intel chips help most, and they go into the benchmarks with credit to you. You can also vote on [which model Tubali supports next](https://github.com/mudbase/tubali/discussions/10).

```sh
curl -fsSL https://raw.githubusercontent.com/mudbase/tubali/main/bench/quick.sh | bash
```

Issues and pull requests are welcome. Start with the [good first issues](https://github.com/mudbase/tubali/labels/good%20first%20issue) or the bigger [help wanted](https://github.com/mudbase/tubali/labels/help%20wanted) ones, and see [CONTRIBUTING.md](CONTRIBUTING.md) for the rules (kernels must be exact, memory is a contract, measure). Questions and results from your own hardware go in [Discussions](https://github.com/mudbase/tubali/discussions). Security reports: [SECURITY.md](SECURITY.md).

If Tubali is useful to you, a star helps other people find it.

## License

Apache-2.0. The quantized kernels are ports of ggml's (MIT); see THIRD_PARTY_NOTICES.md.
