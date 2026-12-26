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
    # Gemma 3: post norms, GELU, sliding-window layers with their own rope, tied output
    "gemma3": ("llama-spm", False, "head", False, False, False),
    # Phi-3: fused QKV and gate/up, LongRoPE factors, partial rotary
    "phi3": ("phi-3", False, None, False, False, False),
    # gpt-oss: biases everywhere, attention sinks, alternating sliding window, YaRN, expert biases
    "gpt-oss": ("qwen2", True, None, True, False, False),
    # Muse Glimmer: normalized embeddings, gated attention output, post norms, rope only in
    # sliding-window layers, logit multiplier and softcap
    "muse-glimmer": ("qwen2", False, "head", False, False, False),
    # Qwen3.5 (also 3.6, 3.8): Gated DeltaNet layers with a full gated-attention layer every
    # fourth, partial M-RoPE, optional multi-token prediction layer; MoE with a gated shared expert
    "qwen35": ("qwen2", False, "head", False, False, False),
    "qwen35moe": ("qwen2", True, "head", False, True, False),
    # Gemma 4: sliding-window layers with small heads and full layers with large ones (fewer
    # KV heads, keys as values, proportional rope), V norm, output scale per layer; optional
    # MoE beside the dense MLP, per-layer token embeddings and layers sharing KV
    "gemma4": ("qwen2", False, "head", False, False, False),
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
    # Qwen3.5
    ap.add_argument("--head-dim", type=int, default=0, help="attention head size (default embd / heads)")
    ap.add_argument("--rope-dim", type=int, default=0, help="rotated dimensions (default all)")
    ap.add_argument("--rope-sections", default="3,3,2,0", help="M-RoPE sections (pairs)")
    ap.add_argument("--ssm-state", type=int, default=32, help="key and value head size of DeltaNet layers")
    ap.add_argument("--ssm-k-heads", type=int, default=4)
    ap.add_argument("--ssm-v-heads", type=int, default=8)
    ap.add_argument("--interval", type=int, default=4, help="every n-th layer is full attention")
    ap.add_argument("--recurrent-array", action="store_true", help="list recurrent layers in the file")
    ap.add_argument("--fused", action="store_true", help="fused attn_qkv_gate and ssm_beta_alpha tensors")
    ap.add_argument("--mtp", type=int, default=0, help="multi-token prediction layers after the main ones")
    # Gemma 4
    ap.add_argument("--moe", action="store_true", help="gemma4: experts beside the dense MLP")
    ap.add_argument("--ple", type=int, default=0, help="gemma4: width of the per-layer token embeddings")
    ap.add_argument("--shared-kv", type=int, default=0, help="gemma4: last layers reading earlier layers' KV")
    ap.add_argument("--swa-pattern", default="1,1,0", help="gemma4: repeating sliding-window (1) / full (0) layers")
    ap.add_argument("--qk-scale", type=float, default=0.25,
                    help="gemma4: query and key norm weights (unscaled attention gets sharp with 1)")
    a = ap.parse_args()

    vocab_name, moe, qk_norm, biases, shared, granite = ARCHES[a.arch]
    if a.arch == "gemma4":
        moe = a.moe
    if a.arch == "olmoe":
        a.kv_heads = a.heads  # OLMoE has no grouped-query attention
    if a.arch in ("gemma3", "muse-glimmer", "gemma4"):
        a.layers = max(a.layers, 4)
    gguf_arch = "llama" if a.arch == "mixtral" else a.arch
    rng = np.random.default_rng(a.seed)
    dt = np.float32 if a.dtype == "f32" else np.float16
    d, hd = a.embd, a.head_dim or a.embd // a.heads
    qwen35 = a.arch in ("qwen35", "qwen35moe")
    if not qwen35:
        a.mtp = 0

    w = gguf.GGUFWriter(a.out, gguf_arch)
    n_vocab = copy_tokenizer(w, os.path.join(LLAMA_CPP, "models", f"ggml-vocab-{vocab_name}.gguf"))
    w.add_name(f"tubali-test-{a.arch}")
    w.add_block_count(a.layers + a.mtp)
    w.add_context_length(a.ctx)
    w.add_embedding_length(d)
    # Mixtral, Granite MoE and OLMoE describe the expert width with feed_forward_length.
    if a.arch == "gemma4":
        w.add_feed_forward_length(a.ff)
    else:
        w.add_feed_forward_length(a.ff if not moe else (a.ff_exp if gguf_arch in ("llama", "granitemoe", "olmoe", "gpt-oss") else a.ff_exp * a.used))
    w.add_head_count(a.heads)
    # gemma4: sliding-window layers (pattern below) have heads of hd and kv-heads KV heads, full
    # layers heads of 2*hd and one KV head
    pat = [x == "1" for x in a.swa_pattern.split(",")]
    g4_swa = [pat[i % len(pat)] for i in range(a.layers)]
    if a.arch == "gemma4":
        w.add_head_count_kv([a.kv_heads if sw else 1 for sw in g4_swa])
        w.add_key_length(2 * hd)
        w.add_value_length(2 * hd)
        w.add_uint32(f"{gguf_arch}.attention.key_length_swa", hd)
        w.add_uint32(f"{gguf_arch}.attention.value_length_swa", hd)
    else:
        w.add_head_count_kv(a.kv_heads)
        w.add_key_length(hd)
        w.add_value_length(hd)
    rope_dim = a.rope_dim or (hd * 3 // 4 if a.arch == "phi3" else hd)
    if a.arch == "gemma4":
        rope_dim = 2 * hd  # full layers rotate their whole (larger) head; rope_freqs stops most pairs
        w.add_uint32(f"{gguf_arch}.rope.dimension_count_swa", hd)
    w.add_rope_dimension_count(rope_dim)
    base = {"llama": 10000.0, "mixtral": 10000.0, "gpt-oss": 150000.0, "phi3": 10000.0,
            "muse-glimmer": 500000.0}.get(a.arch, 1000000.0)
    w.add_rope_freq_base(base)
    w.add_layer_norm_rms_eps(1e-6 if a.arch.startswith("qwen") or a.arch == "gemma3" else 1e-5)
    arch_key = lambda k: f"{gguf_arch}.{k}"  # noqa: E731
    if a.arch == "gemma3":
        # a small window so a 15-token test crosses it; global layers every second layer
        w.add_uint32(arch_key("attention.sliding_window"), 5)
        w.add_uint32(arch_key("attention.sliding_window_pattern"), 2)
        w.add_float32(arch_key("rope.freq_base_swa"), 10000.0)
        w.add_string(arch_key("rope.scaling.type"), "linear")
        w.add_float32(arch_key("rope.scaling.factor"), 8.0)
        w.add_float32(arch_key("final_logit_softcapping"), 4.0)
    if a.arch == "phi3":
        # original context shorter than the test context, so the long factors apply
        w.add_uint32(arch_key("rope.scaling.original_context_length"), 16)
        w.add_float32(arch_key("rope.scaling.attn_factor"), 1.19)
        w.add_uint32(arch_key("attention.sliding_window"), 7)  # llama.cpp ignores it for Phi-3
    if a.arch == "gpt-oss":
        w.add_uint32(arch_key("attention.sliding_window"), 5)
        w.add_string(arch_key("rope.scaling.type"), "yarn")
        w.add_float32(arch_key("rope.scaling.factor"), 32.0)
        w.add_uint32(arch_key("rope.scaling.original_context_length"), 64)
    if a.arch == "gemma4":
        w.add_uint32(arch_key("attention.sliding_window"), 5)
        w.add_array(arch_key("attention.sliding_window_pattern"), g4_swa)
        w.add_float32(arch_key("rope.freq_base_swa"), 10000.0)
        w.add_float32(arch_key("final_logit_softcapping"), 30.0)
        w.add_uint32(arch_key("attention.shared_kv_layers"), a.shared_kv)
        w.add_uint32(arch_key("embedding_length_per_layer_input"), a.ple)
    if a.arch == "muse-glimmer":
        # three sliding-window layers, then one full-attention layer with no rope
        w.add_uint32(arch_key("attention.sliding_window"), 5)
        w.add_array(arch_key("attention.sliding_window_pattern"), [i % 4 < 3 for i in range(a.layers)])
        w.add_float32(arch_key("logit_scale"), 0.1961161345243454)
        w.add_float32(arch_key("final_logit_softcapping"), 20.0)
    if qwen35:
        S, nkh, nvh = a.ssm_state, a.ssm_k_heads, a.ssm_v_heads
        w.add_array(arch_key("rope.dimension_sections"), [int(x) for x in a.rope_sections.split(",")])
        w.add_uint32(arch_key("ssm.conv_kernel"), 4)
        w.add_uint32(arch_key("ssm.state_size"), S)
        w.add_uint32(arch_key("ssm.group_count"), nkh)
        w.add_uint32(arch_key("ssm.time_step_rank"), nvh)
        w.add_uint32(arch_key("ssm.inner_size"), nvh * S)
        recurrent = [(i < a.layers) and (i + 1) % a.interval != 0 for i in range(a.layers + a.mtp)]
        if a.recurrent_array:
            w.add_array(arch_key("attention.recurrent_layers"), recurrent)
        else:
            w.add_uint32(arch_key("full_attention_interval"), a.interval)
        if a.mtp:
            w.add_uint32(arch_key("nextn_predict_layers"), a.mtp)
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

    w.add_tensor("token_embd.weight", rnd(n_vocab, d, std=0.05 if a.arch in ("gemma3", "gemma4") else 0.5))
    # (Muse Glimmer normalizes the embeddings, so their scale does not matter there)
    w.add_tensor("output_norm.weight", norm(d))
    if a.arch not in ("gemma3", "gemma4"):  # Gemma ties the output to the embeddings
        w.add_tensor("output.weight", rnd(n_vocab, d, std=0.05))
    if a.arch == "phi3":
        w.add_tensor("rope_factors_long.weight", (1.0 + np.arange(rope_dim // 2) * 0.5).astype(np.float32))
        w.add_tensor("rope_factors_short.weight", (1.0 + np.arange(rope_dim // 2) * 0.1).astype(np.float32))
    if a.arch == "gemma4":
        # proportional rope: a quarter of the full layers' pairs turn, the rest are held still
        n_rot = hd // 4
        if not all(g4_swa):
            w.add_tensor("rope_freqs.weight", np.array([1.0] * n_rot + [1e30] * (hd - n_rot), dtype=np.float32))
        if a.ple:
            w.add_tensor("per_layer_token_embd.weight", rnd(n_vocab, a.layers * a.ple, std=0.5))
            w.add_tensor("per_layer_model_proj.weight", rnd(a.layers * a.ple, d, std=0.05))
            w.add_tensor("per_layer_proj_norm.weight", norm(a.ple))

    def gemma4_layer(p, i):
        sw = g4_swa[i]
        h = hd if sw else 2 * hd
        nkv = a.kv_heads if sw else 1
        own_kv = i < a.layers - a.shared_kv
        w.add_tensor(p + "attn_norm.weight", norm(d))
        w.add_tensor(p + "attn_q.weight", rnd(a.heads * h, d, std=0.05))
        if own_kv:
            w.add_tensor(p + "attn_k.weight", rnd(nkv * h, d, std=0.05))
            if sw:  # full layers take the keys as values
                w.add_tensor(p + "attn_v.weight", rnd(nkv * h, d, std=0.05))
            w.add_tensor(p + "attn_k_norm.weight", norm(h) * a.qk_scale)
        w.add_tensor(p + "attn_q_norm.weight", norm(h) * a.qk_scale)
        w.add_tensor(p + "attn_output.weight", rnd(d, a.heads * h, std=0.05))
        w.add_tensor(p + "post_attention_norm.weight", norm(d))
        w.add_tensor(p + "ffn_norm.weight", norm(d))
        w.add_tensor(p + "ffn_gate.weight", rnd(a.ff, d, std=0.05))
        w.add_tensor(p + "ffn_up.weight", rnd(a.ff, d, std=0.05))
        w.add_tensor(p + "ffn_down.weight", rnd(d, a.ff, std=0.05))
        w.add_tensor(p + "post_ffw_norm.weight", norm(d))
        w.add_tensor(p + "layer_output_scale.weight", np.array([0.5 + 0.1 * i], dtype=np.float32))
        if moe:
            w.add_tensor(p + "ffn_gate_inp.weight", rnd(a.experts, d, std=a.router_std).astype(np.float32))
            w.add_tensor(p + "ffn_gate_inp.scale", norm(d))
            w.add_tensor(p + "pre_ffw_norm_2.weight", norm(d))
            w.add_tensor(p + "post_ffw_norm_1.weight", norm(d))
            w.add_tensor(p + "post_ffw_norm_2.weight", norm(d))
            w.add_tensor(p + "ffn_gate_up_exps.weight", rnd(a.experts, 2 * a.ff_exp, d, std=0.05))
            w.add_tensor(p + "ffn_down_exps.weight", rnd(a.experts, d, a.ff_exp, std=0.05))
            w.add_tensor(p + "ffn_down_exps.scale", (0.5 + rng.random(a.experts)).astype(np.float32))
        if a.ple:
            w.add_tensor(p + "inp_gate.weight", rnd(a.ple, d, std=0.1))
            w.add_tensor(p + "proj.weight", rnd(d, a.ple, std=0.1))
            w.add_tensor(p + "post_norm.weight", norm(d))

    def qwen35_layer(p, rec, mtp):
        S, nkh, nvh = a.ssm_state, a.ssm_k_heads, a.ssm_v_heads
        kd, vd = S * nkh, S * nvh
        cd = 2 * kd + vd
        w.add_tensor(p + "attn_norm.weight", norm(d))
        w.add_tensor(p + "post_attention_norm.weight", norm(d))
        if rec:
            if a.fused:
                w.add_tensor(p + "attn_qkv_gate.weight", rnd(cd + vd, d, std=0.1))
                w.add_tensor(p + "ssm_beta_alpha.weight", rnd(2 * nvh, d, std=0.1))
            else:
                w.add_tensor(p + "attn_qkv.weight", rnd(cd, d, std=0.1))
                w.add_tensor(p + "attn_gate.weight", rnd(vd, d, std=0.1))
                w.add_tensor(p + "ssm_beta.weight", rnd(nvh, d, std=0.1))
                w.add_tensor(p + "ssm_alpha.weight", rnd(nvh, d, std=0.1))
            # taps [channel][4]; ggml shape [4, channels]
            w.add_tensor(p + "ssm_conv1d.weight", (rng.standard_normal((cd, 4)) * 0.5).astype(np.float32))
            # as the reference model initializes them: A in [1, 16), dt in [0.001, 0.1]
            A = rng.uniform(1.0, 16.0, nvh)
            dtv = np.exp(rng.uniform(np.log(0.001), np.log(0.1), nvh))
            w.add_tensor(p + "ssm_a", (-A).astype(np.float32))
            w.add_tensor(p + "ssm_dt.bias", (dtv + np.log(-np.expm1(-dtv))).astype(np.float32))
            w.add_tensor(p + "ssm_norm.weight", norm(S))
            w.add_tensor(p + "ssm_out.weight", rnd(d, vd, std=0.05))
        else:
            w.add_tensor(p + "attn_q.weight", rnd(2 * a.heads * hd, d, std=0.05))
            w.add_tensor(p + "attn_k.weight", rnd(a.kv_heads * hd, d, std=0.05))
            w.add_tensor(p + "attn_v.weight", rnd(a.kv_heads * hd, d, std=0.05))
            w.add_tensor(p + "attn_output.weight", rnd(d, a.heads * hd, std=0.05))
            w.add_tensor(p + "attn_q_norm.weight", norm(hd))
            w.add_tensor(p + "attn_k_norm.weight", norm(hd))
        if mtp:
            w.add_tensor(p + "nextn.eh_proj.weight", rnd(d, 2 * d, std=0.05))
            w.add_tensor(p + "nextn.enorm.weight", norm(d))
            w.add_tensor(p + "nextn.hnorm.weight", norm(d))
            w.add_tensor(p + "nextn.shared_head_norm.weight", norm(d))
        if moe:
            w.add_tensor(p + "ffn_gate_inp.weight", rnd(a.experts, d, std=a.router_std).astype(np.float32))
            w.add_tensor(p + "ffn_gate_exps.weight", rnd(a.experts, a.ff_exp, d, std=0.05))
            w.add_tensor(p + "ffn_up_exps.weight", rnd(a.experts, a.ff_exp, d, std=0.05))
            w.add_tensor(p + "ffn_down_exps.weight", rnd(a.experts, d, a.ff_exp, std=0.05))
            w.add_tensor(p + "ffn_gate_shexp.weight", rnd(a.ff_shexp, d, std=0.05))
            w.add_tensor(p + "ffn_up_shexp.weight", rnd(a.ff_shexp, d, std=0.05))
            w.add_tensor(p + "ffn_down_shexp.weight", rnd(d, a.ff_shexp, std=0.05))
            w.add_tensor(p + "ffn_gate_inp_shexp.weight", rnd(d, std=0.1).astype(np.float32))
        else:
            w.add_tensor(p + "ffn_gate.weight", rnd(a.ff, d, std=0.05))
            w.add_tensor(p + "ffn_up.weight", rnd(a.ff, d, std=0.05))
            w.add_tensor(p + "ffn_down.weight", rnd(d, a.ff, std=0.05))

    for i in range(a.layers + a.mtp):
        p = f"blk.{i}."
        if qwen35:
            qwen35_layer(p, i < a.layers and (i + 1) % a.interval != 0, i >= a.layers)
            continue
        if a.arch == "gemma4":
            gemma4_layer(p, i)
            continue
        w.add_tensor(p + "attn_norm.weight", norm(d))
        if a.arch == "phi3":
            w.add_tensor(p + "attn_qkv.weight", rnd((a.heads + 2 * a.kv_heads) * hd, d, std=0.05))
        else:
            w.add_tensor(p + "attn_q.weight", rnd(a.heads * hd, d, std=0.05))
            w.add_tensor(p + "attn_k.weight", rnd(a.kv_heads * hd, d, std=0.05))
            w.add_tensor(p + "attn_v.weight", rnd(a.kv_heads * hd, d, std=0.05))
        w.add_tensor(p + "attn_output.weight", rnd(d, a.heads * hd, std=0.05))
        if biases:
            w.add_tensor(p + "attn_q.bias", rnd(a.heads * hd, std=0.1).astype(np.float32))
            w.add_tensor(p + "attn_k.bias", rnd(a.kv_heads * hd, std=0.1).astype(np.float32))
            w.add_tensor(p + "attn_v.bias", rnd(a.kv_heads * hd, std=0.1).astype(np.float32))
        if a.arch == "gpt-oss":
            w.add_tensor(p + "attn_output.bias", rnd(d, std=0.1).astype(np.float32))
            w.add_tensor(p + "attn_sinks.weight", rnd(a.heads, std=1.0).astype(np.float32))
        if qk_norm == "head":
            w.add_tensor(p + "attn_q_norm.weight", norm(hd))
            w.add_tensor(p + "attn_k_norm.weight", norm(hd))
        elif qk_norm == "full":
            w.add_tensor(p + "attn_q_norm.weight", norm(a.heads * hd))
            w.add_tensor(p + "attn_k_norm.weight", norm(a.kv_heads * hd))
        if a.arch == "gpt-oss":
            # gpt-oss's pre-feed-forward norm is called post_attention_norm
            w.add_tensor(p + "post_attention_norm.weight", norm(d))
        else:
            w.add_tensor(p + "ffn_norm.weight", norm(d))
        if a.arch in ("gemma3", "muse-glimmer"):
            w.add_tensor(p + "post_attention_norm.weight", norm(d))
            w.add_tensor(p + "post_ffw_norm.weight", norm(d))
        if a.arch == "muse-glimmer":
            w.add_tensor(p + "attn_gate.weight", rnd(a.heads * hd, d, std=0.1))
        if moe:
            w.add_tensor(p + "ffn_gate_inp.weight", rnd(a.experts, d, std=a.router_std).astype(np.float32))
            w.add_tensor(p + "ffn_gate_exps.weight", rnd(a.experts, a.ff_exp, d, std=0.05))
            w.add_tensor(p + "ffn_up_exps.weight", rnd(a.experts, a.ff_exp, d, std=0.05))
            w.add_tensor(p + "ffn_down_exps.weight", rnd(a.experts, d, a.ff_exp, std=0.05))
            if a.arch == "gpt-oss":
                w.add_tensor(p + "ffn_gate_inp.bias", rnd(a.experts, std=0.5).astype(np.float32))
                w.add_tensor(p + "ffn_gate_exps.bias", rnd(a.experts, a.ff_exp, std=0.3).astype(np.float32))
                w.add_tensor(p + "ffn_up_exps.bias", rnd(a.experts, a.ff_exp, std=0.3).astype(np.float32))
                w.add_tensor(p + "ffn_down_exps.bias", rnd(a.experts, d, std=0.1).astype(np.float32))
            if shared:
                w.add_tensor(p + "ffn_gate_shexp.weight", rnd(a.ff_shexp, d, std=0.05))
                w.add_tensor(p + "ffn_up_shexp.weight", rnd(a.ff_shexp, d, std=0.05))
                w.add_tensor(p + "ffn_down_shexp.weight", rnd(d, a.ff_shexp, std=0.05))
                if a.arch == "qwen2moe":
                    w.add_tensor(p + "ffn_gate_inp_shexp.weight", rnd(d, std=0.1).astype(np.float32))
        elif a.arch == "phi3":
            w.add_tensor(p + "ffn_up.weight", rnd(2 * a.ff, d, std=0.05))
            w.add_tensor(p + "ffn_down.weight", rnd(d, a.ff, std=0.05))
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
