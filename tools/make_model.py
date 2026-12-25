#!/usr/bin/env python3
"""Write a small model with random weights, for testing Tubali against llama.cpp.

The weights are random, so the text it writes is nonsense, but every layer type,
tensor name and metadata key is the real one for the chosen architecture. The
vocabulary is copied from one of llama.cpp's reference vocabulary files.

Usage:
  make_model.py --arch qwen3moe --out m.gguf [--layers 4 --embd 256 --experts 16 --used 4 ...]

Then quantize with llama.cpp:  llama-quantize m.gguf m-q4km.gguf Q4_K_M
"""
import argparse
import os
import sys

import numpy as np

LLAMA_CPP = os.environ.get("LLAMA_CPP", os.path.join(os.path.dirname(__file__), "../../refs/llama.cpp"))
sys.path.insert(0, os.path.join(LLAMA_CPP, "gguf-py"))
import gguf  # noqa: E402

ARCHES = {
    # name: (vocab file, moe, qk_norm, biases, shared expert, granite scales)
    "llama": ("llama-spm", False, None, False, False, False),
    "mixtral": ("llama-spm", True, None, False, False, False),
    "qwen2": ("qwen2", False, None, True, False, False),
    "qwen3": ("qwen2", False, "head", False, False, False),
    "qwen2moe": ("qwen2", True, None, True, True, False),
    "qwen3moe": ("qwen2", True, "head", False, False, False),
    "olmoe": ("qwen2", True, "full", False, False, False),
    "granitemoe": ("refact", True, None, False, False, True),
}


def copy_tokenizer(w, vocab_path):
    r = gguf.GGUFReader(vocab_path)
    f = r.fields
    get = lambda k: f[k].contents() if k in f else None  # noqa: E731
    w.add_tokenizer_model(get("tokenizer.ggml.model"))
    if get("tokenizer.ggml.pre") is not None:
        w.add_tokenizer_pre(get("tokenizer.ggml.pre"))
    tokens = get("tokenizer.ggml.tokens")
    w.add_token_list(tokens)
    if get("tokenizer.ggml.token_type") is not None:
        w.add_token_types(get("tokenizer.ggml.token_type"))
    if get("tokenizer.ggml.scores") is not None:
        w.add_token_scores(get("tokenizer.ggml.scores"))
    if get("tokenizer.ggml.merges") is not None:
        w.add_token_merges(get("tokenizer.ggml.merges"))
    for key, fn in [
        ("tokenizer.ggml.bos_token_id", w.add_bos_token_id),
        ("tokenizer.ggml.eos_token_id", w.add_eos_token_id),
        ("tokenizer.ggml.unknown_token_id", w.add_unk_token_id),
        ("tokenizer.ggml.padding_token_id", w.add_pad_token_id),
        ("tokenizer.ggml.add_bos_token", w.add_add_bos_token),
        ("tokenizer.ggml.add_eos_token", w.add_add_eos_token),
    ]:
        v = get(key)
        if v is not None:
            fn(v)
    return len(tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=sorted(ARCHES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--embd", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--ff", type=int, default=512, help="dense feed-forward width")
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--used", type=int, default=4)
    ap.add_argument("--ff-exp", type=int, default=256)
    ap.add_argument("--ff-shexp", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--router-std", type=float, default=0.5,
                    help="router weight scale; larger values make routing less uniform")
    ap.add_argument("--dtype", default="f32", choices=["f32", "f16"])
    a = ap.parse_args()

    vocab_name, moe, qk_norm, biases, shared, granite = ARCHES[a.arch]
    if a.arch == "olmoe":
        a.kv_heads = a.heads  # OLMoE has no grouped-query attention
    gguf_arch = "llama" if a.arch == "mixtral" else a.arch
    rng = np.random.default_rng(a.seed)
    dt = np.float32 if a.dtype == "f32" else np.float16
    d, hd = a.embd, a.embd // a.heads

    w = gguf.GGUFWriter(a.out, gguf_arch)
    n_vocab = copy_tokenizer(w, os.path.join(LLAMA_CPP, "models", f"ggml-vocab-{vocab_name}.gguf"))
    w.add_name(f"tubali-test-{a.arch}")
    w.add_block_count(a.layers)
    w.add_context_length(a.ctx)
    w.add_embedding_length(d)
    # Mixtral, Granite MoE and OLMoE describe the expert width with feed_forward_length.
    w.add_feed_forward_length(a.ff if not moe else (a.ff_exp if gguf_arch in ("llama", "granitemoe", "olmoe") else a.ff_exp * a.used))
    w.add_head_count(a.heads)
    w.add_head_count_kv(a.kv_heads)
    w.add_key_length(hd)
    w.add_value_length(hd)
    w.add_rope_dimension_count(hd)
    w.add_rope_freq_base(10000.0 if a.arch in ("llama", "mixtral") else 1000000.0)
    w.add_layer_norm_rms_eps(1e-6 if a.arch.startswith("qwen") else 1e-5)
    w.add_vocab_size(n_vocab)
    w.add_file_type(gguf.LlamaFileType.ALL_F32 if a.dtype == "f32" else gguf.LlamaFileType.MOSTLY_F16)
    if moe:
        w.add_expert_count(a.experts)
        w.add_expert_used_count(a.used)
        w.add_expert_feed_forward_length(a.ff_exp)
        if shared:
            w.add_expert_shared_feed_forward_length(a.ff_shexp)
    if granite:
        w.add_embedding_scale(12.0)
        w.add_residual_scale(0.22)
        w.add_attention_scale(0.015625)
        w.add_logit_scale(4.0)

    def rnd(*shape, std=0.02):
        # gguf tensors are written in numpy (row-major, slowest first) order:
        # a [rows, cols] array becomes ggml shape [cols, rows].
        return (rng.standard_normal(shape) * std).astype(dt)

    def norm(n):
        return (1.0 + rng.standard_normal(n) * 0.05).astype(np.float32)

    w.add_tensor("token_embd.weight", rnd(n_vocab, d, std=0.5))
    w.add_tensor("output_norm.weight", norm(d))
    w.add_tensor("output.weight", rnd(n_vocab, d, std=0.05))
    for i in range(a.layers):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", norm(d))
        w.add_tensor(p + "attn_q.weight", rnd(a.heads * hd, d, std=0.05))
        w.add_tensor(p + "attn_k.weight", rnd(a.kv_heads * hd, d, std=0.05))
        w.add_tensor(p + "attn_v.weight", rnd(a.kv_heads * hd, d, std=0.05))
        w.add_tensor(p + "attn_output.weight", rnd(d, a.heads * hd, std=0.05))
        if biases:
            w.add_tensor(p + "attn_q.bias", rnd(a.heads * hd, std=0.1).astype(np.float32))
            w.add_tensor(p + "attn_k.bias", rnd(a.kv_heads * hd, std=0.1).astype(np.float32))
            w.add_tensor(p + "attn_v.bias", rnd(a.kv_heads * hd, std=0.1).astype(np.float32))
        if qk_norm == "head":
            w.add_tensor(p + "attn_q_norm.weight", norm(hd))
            w.add_tensor(p + "attn_k_norm.weight", norm(hd))
        elif qk_norm == "full":
            w.add_tensor(p + "attn_q_norm.weight", norm(a.heads * hd))
            w.add_tensor(p + "attn_k_norm.weight", norm(a.kv_heads * hd))
        w.add_tensor(p + "ffn_norm.weight", norm(d))
        if moe:
            w.add_tensor(p + "ffn_gate_inp.weight", rnd(a.experts, d, std=a.router_std).astype(np.float32))
            w.add_tensor(p + "ffn_gate_exps.weight", rnd(a.experts, a.ff_exp, d, std=0.05))
            w.add_tensor(p + "ffn_up_exps.weight", rnd(a.experts, a.ff_exp, d, std=0.05))
            w.add_tensor(p + "ffn_down_exps.weight", rnd(a.experts, d, a.ff_exp, std=0.05))
            if shared:
                w.add_tensor(p + "ffn_gate_shexp.weight", rnd(a.ff_shexp, d, std=0.05))
                w.add_tensor(p + "ffn_up_shexp.weight", rnd(a.ff_shexp, d, std=0.05))
                w.add_tensor(p + "ffn_down_shexp.weight", rnd(d, a.ff_shexp, std=0.05))
                if a.arch == "qwen2moe":
                    w.add_tensor(p + "ffn_gate_inp_shexp.weight", rnd(d, std=0.1).astype(np.float32))
        else:
            w.add_tensor(p + "ffn_gate.weight", rnd(a.ff, d, std=0.05))
            w.add_tensor(p + "ffn_up.weight", rnd(a.ff, d, std=0.05))
            w.add_tensor(p + "ffn_down.weight", rnd(d, a.ff, std=0.05))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
