# Server

`tubali serve MODEL` serves one model on `127.0.0.1:8080` with no keys, for development. For customers, use a config file: `tubali serve --config server.toml` (see [examples/server.toml](../examples/server.toml)). With `--config`, engine settings come from the file and engine flags on the command line are ignored; `MODEL`, `--listen`, `--model-name`, `--max-context`, `--max-running` and `--usage-log` override the file.

## Configuration

### `[server]`

| Key | Default | Meaning |
|---|---|---|
| `listen` | `127.0.0.1:8080` | Address to listen on |
| `model` | | GGUF file (relative paths are relative to the config file) |
| `model_name` | file name | Name reported by `/v1/models` and in responses |
| `admin_key` | none | `sha256:` digest of the key for `/admin/*` and `/metrics` |
| `usage_log` | none | File that gets one JSON line per finished request |
| `max_running` | 16 | Requests generating at once, across all customers |
| `prefill_chunk` | 256 | Most prompt tokens read for one request in one step |
| `default_max_tokens` | 512 | Completion length when a request gives none |
| `max_context` | 4096 | Longest request, prompt and completion together (also capped by the model and `kv_tokens`) |
| `body_limit` | `4M` | Largest request body |
| `chat_template` | from the model | A Jinja template to use instead |
| `tenants_file` | none | Where tenants created through the admin API are saved (JSON) |
| `prompt_cache` | 32 | Finished requests kept so later ones that start the same way skip that part (per tenant; 0 turns it off) |
| `service_keys` | none | `sha256:` digests of keys a trusted backend uses; it names the tenant in `X-Tubali-Tenant` ([gateway mode](gateway.md)) |
| `default_tenant` | none | A table of limits for tenants a service key names before they exist; they are then created on first use |

### `[engine]`

| Key | Default | Meaning |
|---|---|---|
| `threads` | all CPUs | Compute threads |
| `budget` | available memory minus `reserve` | Hard ceiling for the whole process: weights, KV cache, buffers, expert cache and the process's own memory (`"2G"`, `"512M"`). See [what the memory limit covers](../README.md#what-the-memory-limit-covers) |
| `mode` | `auto` | `auto`, `ram`, `stream` or `mmap` |
| `kv_tokens` | 4096 | KV cache tokens shared by all running requests |
| `kv_type` | `f16` | `f16`, or `q8` for 8-bit keys and values (about half the memory) |
| `recurrent_seqs` | `4` | requests with a recurrent state to reserve memory for (Qwen3.5 and other models with linear-attention layers; each state is a fixed size, about 60 MB per request on Qwen3.5-35B-A3B). More requests wait, and cached prompts make way |
| `max_batch` | 256 | Most tokens in one step |
| `io_threads` | 8 | Expert reader threads |
| `demand_threads` | 3 | Of those, threads kept for reads compute is waiting for |
| `policy` | `crf` | Expert eviction: `crf` (a use count that fades with a half-life of 128 tokens), `lru` or `lfu` |
| `prefetch` | true | Read experts ahead for coming layers |
| `prefetch_depth` | 3 | Layers ahead to predict |
| `prefetch_threshold` | 0.8 | Read an expert ahead when the learned chance it is needed is at least this |
| `prefetch_inflight` | 16 | Most experts being read ahead at once |
| `draft` | 8 | Most tokens to guess per step from earlier text (speculative decoding); 0 turns it off |
| `draft_min_ngram` | 3 | Shortest run of repeated tokens whose continuation is guessed |
| `model_draft` | none | A small model of the same family that makes the guesses instead (it must share the vocabulary) |
| `draft_p_min` | 0.6 | Stop a draft when the draft model's best token is less likely than this |
| `prefetch_rate`, `io_rate` | unlimited | Read rate caps (`"200M"` per second) |
| `io_priority` | `low` | `normal`, `low` or `idle` |
| `nice` | 0 | CPU nice value for compute threads |
| `batch_sched` | false | Run compute threads as `SCHED_BATCH` |
| `adaptive` | false | Give expert memory back under memory pressure |
| `cache_slots` | from the budget | Exact number of expert slots (for experiments) |
| `reserve` | `1G` | Memory left for other programs when the budget is automatic |

### `[[tenant]]`

| Key | Default | Meaning |
|---|---|---|
| `id` | | Name used in the usage log and metrics |
| `name` | none | Display name |
| `keys` | | `sha256:` digests from `tubali keygen` (plain keys work, with a warning) |
| `weight` | 1 | Share of the model when the server is busy |
| `max_concurrent` | 4 | Requests generating at once |
| `max_queue` | 32 | Requests waiting beyond those |
| `tokens_per_minute` | unlimited | Prompt and completion tokens per minute |
| `monthly_tokens` | unlimited | Tokens per calendar month (UTC) |
| `max_tokens` | unlimited | Largest completion a request may ask for |

With no `[[tenant]]` entries, no `tenants_file` and no `service_keys`, the server is open: no key needed, one shared customer.

Tenants come from the config file (fixed while the server runs), from the admin API (saved to `tenants_file`), or from gateway mode, where a backend holding a service key names the tenant on each request. See [Running Tubali behind your backend](gateway.md).

## Endpoints

| Endpoint | Key | What it does |
|---|---|---|
| `POST /v1/chat/completions` | customer | Chat, OpenAI format; `"stream": true` for server-sent events; `stream_options.include_usage` adds a usage event |
| `POST /v1/completions` | customer | Plain text completion |
| `POST /v1/embeddings` | customer | Embeddings, OpenAI format: `input` as text, a list, or token ids; `dimensions`; `encoding_format: "base64"`; `pooling` (`mean`, `last`, `cls`) for models whose file doesn't say |
| `POST /v1/rerank` (also `/rerank`) | customer | Scores `documents` against a `query`, best first (`top_n`, `return_documents`): with a reranker's classifier head or rerank template, or with a chat model asked yes or no |
| `GET /v1/models` | customer | The served model and its memory plan |
| `GET /v1/usage` | customer | The caller's usage this month and its limits |
| `GET /health` | none | Liveness |
| `GET /admin/usage` | admin | Usage of every customer since the server started (`?tenant=` for one) |
| `GET /admin/usage/log` | admin | Per-request records from the usage log, paged with `after` and `limit`; for billing |
| `GET /admin/tenants`, `GET /admin/tenants/{id}` | admin | Tenants with their limits, key digests and usage |
| `PUT /admin/tenants/{id}` | admin | Create a tenant or change its limits |
| `DELETE /admin/tenants/{id}` | admin | Remove a tenant |
| `POST /admin/tenants/{id}/keys` | admin | Make a key for a tenant (returned once) |
| `DELETE /admin/tenants/{id}/keys/{digest}` | admin | Revoke a key |
| `GET /admin/status` | admin | Running and waiting requests, virtual times, memory, expert cache |
| `GET /metrics` | admin | Prometheus metrics |

Keys go in `Authorization: Bearer <key>` (or `x-api-key`). With a service key, the tenant goes in `X-Tubali-Tenant`. Sampling: `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repeat_penalty`, `seed`, `stop` (up to 16 strings), `max_tokens` or `max_completion_tokens`. Not supported yet: `n` above 1, `logprobs`, `echo`.

More request fields:

- **Structured output.** `response_format: {"type": "json_object"}` or `{"type": "json_schema", "json_schema": {"schema": ...}}`, or (llama.cpp's extensions) `json_schema` or a GBNF `grammar`. The output is held to it while sampling, token by token.
- **Tools.** `tools` (OpenAI function definitions), `tool_choice` (`auto`, `none`, `required` or a named function; the last two make the model call, with arguments that fit the schema) and `parallel_tool_calls`. Calls come back as `tool_calls`, streamed or not, in the format the model was trained on (Hermes and Qwen, Granite, Mistral, Llama 3, gpt-oss, Muse, Gemma 4). Models whose template knows nothing of tools get them in the system prompt and answer in a JSON format held by a grammar.
- **Reasoning.** For models that think first (`<think>` blocks, gpt-oss's analysis channel, Gemma 4's thought channel, Muse messages to `self`), the thinking goes to `reasoning_content` and the answer to `content`, streamed as `delta.reasoning_content` and `delta.content`. `reasoning_format: "none"` leaves everything in `content`. Earlier assistant turns may carry `reasoning_content` (or `thinking`) back.
- **Template variables.** `reasoning_effort` (`low`, `medium`, `high` for gpt-oss) and `chat_template_kwargs` (such as `{"enable_thinking": false}` for Qwen3) reach the chat template.
- **Prompt caching** needs nothing: `usage.prompt_tokens_details.cached_tokens` says how many prompt tokens came from an earlier request of the same customer.

Responses carry the OpenAI fields plus `timings`: `queue_ms`, `time_to_first_token_ms`, `total_ms`, `compute_ms` and `disk_read_bytes`.

## Errors and limits

| Status | `error.code` | When |
|---|---|---|
| 400 | `context_length_exceeded` | The prompt alone reaches `max_context` |
| 400 | none | A bad request: invalid JSON, `n` above 1, empty prompt, a template error |
| 400 | `invalid_tenant` | A service key without a valid `X-Tubali-Tenant` |
| 401 | `invalid_api_key` | Missing or unknown key |
| 404 | `unknown_tenant` | A service key naming a tenant that doesn't exist, with no `default_tenant` set |
| 429 | `rate_limit_exceeded` | Too many requests in flight, or over `tokens_per_minute` (with `Retry-After`) |
| 429 | `insufficient_quota` | `monthly_tokens` used up |
| 503 | `shutting_down` | The server is stopping |

A client that disconnects stops its request at the next step. On `SIGTERM` or Ctrl-C the server stops taking requests and finishes the ones it has.

## Usage log

Each finished request appends one line:

```json
{"ts":1798197321,"tenant":"acme","request_id":"chatcmpl-...","model":"granite-3.1-1b-a400m","prompt_tokens":48,"completion_tokens":3,"finish_reason":"stop","queue_ms":0,"time_to_first_token_ms":846,"total_ms":917,"compute_ms":916,"disk_read_bytes":0}
```

`finish_reason` is `stop`, `length`, `cancelled` or `error`. `compute_ms` and `disk_read_bytes` are the request's share of each step it took part in. At start the server re-reads the log to restore each customer's monthly token count. `GET /admin/usage/log` serves the same records over HTTP: keep the `next` offset it returns and pass it back as `after`, and each record arrives exactly once.

## Running as a systemd service

`deploy/tubali.service` is a ready-made unit for Ubuntu 22.04 and later (and any recent Debian, Fedora or Arch Linux with systemd).

**Install**

```sh
# 1. Copy the binary.
sudo cp tubali /usr/local/bin/tubali

# 2. Create a dedicated user with no login shell.
sudo useradd --system --no-create-home --shell /usr/sbin/nologin tubali

# 3. Create the config and runtime directories.
sudo mkdir -p /etc/tubali /var/lib/tubali /var/log/tubali
sudo chown tubali:tubali /var/lib/tubali /var/log/tubali

# 4. Put your config file in place.
sudo cp server.toml /etc/tubali/config.toml

# 5. Install and start the unit.
sudo cp deploy/tubali.service /etc/systemd/system/tubali.service
sudo systemctl daemon-reload
sudo systemctl enable --now tubali
```

**Check the server is up**

```sh
systemctl status tubali
journalctl -u tubali -f
```

**Memory limit**

The unit sets `MemoryMax=15G`. Adjust this to match the `budget` you put in `config.toml`, adding about 200 MB for the process's own overhead. For example, with `budget = "12G"` set `MemoryMax=13G`. The kernel enforces this ceiling on top of Tubali's own limit, so the process is stopped rather than the whole box swapping.

**Upgrading**

Replace the binary and reload:

```sh
sudo systemctl stop tubali
sudo cp tubali-new /usr/local/bin/tubali
sudo systemctl start tubali
```
