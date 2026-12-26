# Contributing

Thanks for helping. Tubali is young, so issues describing what you tried to run (model, quantization, CPU, memory budget, what happened) are as useful as code.

## Help without writing code

- Run `curl -fsSL https://raw.githubusercontent.com/mudbase/tubali/main/bench/quick.sh | bash` and post the output in [Share your numbers](https://github.com/mudbase/tubali/discussions/9). AMD, ARM and older Intel machines help most.
- Ask for a model with the model request issue template, or vote in [which model comes next](https://github.com/mudbase/tubali/discussions/10).
- Write a guide for a tool you already use with Tubali's OpenAI-compatible API (Open WebUI, a coding assistant, LangChain): issues labelled `documentation` list the ones we want.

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

## Where to start

- Issues labelled [good first issue](https://github.com/mudbase/tubali/labels/good%20first%20issue) are small and well described: a Dockerfile, a systemd unit, guides and examples, benchmarks on ARM servers.
- [help wanted](https://github.com/mudbase/tubali/labels/help%20wanted) issues are bigger: benchmarks on AMD EPYC, a Windows build, DeepSeek's attention (MLA).
- A model that does not load, or gives different answers from llama.cpp, is worth an issue on its own: say which GGUF file, which quantization and what you ran.
- Questions, ideas and results from your own hardware go in [Discussions](https://github.com/mudbase/tubali/discussions).

Comment on an issue before starting something large, so two people do not build the same thing.
