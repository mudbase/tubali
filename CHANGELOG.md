# Changelog

## 0.1.0 (unreleased)

First public version.

- Engine: GGUF models (Llama, Mistral, Mixtral, Qwen2, Qwen3, Qwen2-MoE, Qwen3-MoE, OLMoE, Granite, Granite MoE), F32 to Q2_K formats, AVX2 and AVX-512 kernels, tiled batch kernels with bit-identical results
- Memory engine: hard memory budget, experts streamed from SSD with direct I/O into a fixed cache, next-layer prediction, LRU, LFU and CRF eviction, adaptive mode driven by memory and I/O pressure
- Server: OpenAI-compatible chat and completions with streaming, per-customer keys, weighted fair scheduling with continuous batching, rate limits, monthly quotas, usage log, Prometheus metrics
- Customers added, changed and removed while the server runs (admin API, saved to a file), gateway mode for platforms that keep their own keys (service key plus `X-Tubali-Tenant`, optional automatic creation with default limits), and a pageable usage log for billing
- Routing statistics in `tubali bench` (experts used per layer, share of the busiest tenth); `--feed random` (the default) feeds random tokens like llama-bench
- Tokenizer matching llama.cpp on its reference vocabularies; Jinja chat templates from the model file
- TypeScript SDK
- Benchmarks: inside a memory limit, next to a database, and a 30B-class layout (`tools/make_big_model.py`) in 2 to 4 GiB
