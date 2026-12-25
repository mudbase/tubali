# Contributing

Thanks for helping. Tubali is young, so issues describing what you tried to run (model, quantization, CPU, memory budget, what happened) are as useful as code.

## Build and test

```sh
cargo build --release
cargo test --release --workspace
```

The tokenizer and chat-template tests compare against llama.cpp's reference files. Point them at a llama.cpp checkout to run them in full:

```sh
TUBALI_VOCAB_DIR=../llama.cpp/models TUBALI_TEMPLATE_DIR=../llama.cpp/models/templates cargo test --release --workspace
```

`tools/check_matrix.sh` runs every test model through Tubali and llama.cpp and checks streaming and batch invariance. Make the models with `tools/make_model.py` and llama.cpp's `llama-quantize`, and build `tools/llama_logits.cpp` (instructions at its top).

## Rules for changes

- **Kernels must be exact.** A new or faster kernel has to give bit-identical results to the single-row kernel of the same type (see `tiled_kernels_match_single_row_kernels_exactly`). That is what keeps results independent of batching and streaming. A kernel with different arithmetic needs a new type of its own, tested against the dequantized reference.
- **Memory is a contract.** Anything that allocates per request or per token belongs in the memory plan. If the budget can be exceeded, it is a bug.
- **Measure.** Performance changes come with before and after numbers from `tubali bench` (and `TUBALI_PROFILE=1` for where the time went), on the same machine, back to back.
- Run `cargo fmt` and keep `cargo build` free of warnings.

## Good first areas

- Kernels for more types (IQ4_NL, IQ4_XS), VNNI versions of the batch kernels, ARM NEON versions
- Architectures: DeepSeek (MLA attention), Qwen3-Next, Gemma
- An io_uring reader for the expert cache
- Tools calls and `logprobs` in the server
