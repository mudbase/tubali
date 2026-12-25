# Changelog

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
