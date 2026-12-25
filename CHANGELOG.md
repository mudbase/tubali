# Changelog

## 0.1.0 (unreleased)

First public version.

- Engine: GGUF models (Llama, Mistral, Mixtral, Qwen2, Qwen3, Qwen2-MoE, Qwen3-MoE, OLMoE, Granite, Granite MoE), F32 to Q2_K formats, AVX2 and AVX-512 kernels, tiled batch kernels with bit-identical results
- Memory engine: hard memory budget, experts streamed from SSD with direct I/O into a fixed cache, next-layer prediction, LRU, LFU and CRF eviction, adaptive mode driven by memory and I/O pressure
- Server: OpenAI-compatible chat and completions with streaming, per-customer keys, weighted fair scheduling with continuous batching, rate limits, monthly quotas, usage log, Prometheus metrics
- Tokenizer matching llama.cpp on its reference vocabularies; Jinja chat templates from the model file
- TypeScript SDK
- Benchmarks: inside a memory limit, and next to a database
