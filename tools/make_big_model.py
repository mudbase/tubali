#!/usr/bin/env python3
"""Write a large mixture-of-experts model with real shapes and random quantized weights.

For speed and memory tests when real weights can't be downloaded. The file has the
exact layout of a real model (by default Qwen3-30B-A3B in a Q4_K_M-like mix), so
loading, memory planning, disk reads and compute cost are the same; the text it
writes is nonsense. Data is streamed to disk, so a 17 GiB file needs little RAM.

Weights are random with zero mean, so tokens are routed to experts almost uniformly:
the worst case for an expert cache. Real models reuse some experts far more than
others, so they cache better than this file.

  make_big_model.py --out qwen3-30b-a3b-shape.gguf
  make_big_model.py --out small.gguf --layers 4        # quick check
"""
import argparse
import os
import sys
import time

import numpy as np

LLAMA_CPP = os.environ.get("LLAMA_CPP", os.path.join(os.path.dirname(__file__), "../../refs/llama.cpp"))
sys.path.insert(0, os.path.join(LLAMA_CPP, "gguf-py"))
import gguf  # noqa: E402

Q = gguf.GGMLQuantizationType
BLOCK = {Q.Q4_K: (256, 144), Q.Q6_K: (256, 210)}


def block_pool(ty, rng, n_blocks=65536, scale=1.0):
    """Random blocks of one type with small, finite scales (weights of about +-0.03 * scale)."""
    _, size = BLOCK[ty]
    b = np.frombuffer(rng.bytes(n_blocks * size), dtype=np.uint8).reshape(n_blocks, size).copy()
    if ty == Q.Q4_K:
        # Give every sub-block the same 6-bit scale and min v, and set dmin = 7.5 d, so a
        # weight is d*v*(q - 7.5): zero on average. Blocks with a positive average push
        # every token's hidden state the same way, and the router then sends all tokens to
        # the same few experts, which would make the test far too easy for a cache.
        v = rng.integers(8, 64, size=(n_blocks, 1), dtype=np.uint8)
        lo = (v & 63) | (((v >> 4) & 3) << 6)
        b[:, 4:8] = lo  # scales of sub-blocks 0-3 (+ top bits of 4-7)
        b[:, 8:12] = lo  # mins of sub-blocks 0-3 (+ top bits of 4-7)
        b[:, 12:16] = (v & 0xF) | ((v & 0xF) << 4)  # low bits of scales and mins 4-7
        b[:, 0:2] = np.frombuffer(np.float16(1e-4 * scale).tobytes(), dtype=np.uint8)  # d
        b[:, 2:4] = np.frombuffer(np.float16(7.5e-4 * scale).tobytes(), dtype=np.uint8)  # dmin
    else:  # Q6_K: int8 scales in [-8, 7], then d
        b[:, 192:208] = ((b[:, 192:208] & 0x0F).astype(np.int16) - 8).astype(np.int8).view(np.uint8)
        b[:, 208:210] = np.frombuffer(np.float16(1e-4 * scale).tobytes(), dtype=np.uint8)
    return b.reshape(-1)


def use_more_bits(i, n):
    # llama.cpp's Q4_K_M rule for which layers get Q6_K attn_v and ffn_down
    return i < n // 8 or i >= 7 * n // 8 or (i - n // 8) % 3 == 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--embd", type=int, default=2048)
    ap.add_argument("--heads", type=int, default=32)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--experts", type=int, default=128)
    ap.add_argument("--used", type=int, default=8)
    ap.add_argument("--ff-exp", type=int, default=768)
    ap.add_argument("--ctx", type=int, default=40960)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--routing", choices=["natural", "uniform"], default="natural",
                    help="natural: random weights, whose token states converge with depth so deep "
                    "layers send most tokens to a few experts (easy to cache). uniform: attention "
                    "and expert outputs are tiny, so each token keeps its own state and is routed "
                    "to experts at random (the worst case for a cache)")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    pools = {ty: block_pool(ty, rng) for ty in BLOCK}
    # outputs that write into the residual stream: tiny in "uniform" mode
    quiet = {ty: block_pool(ty, rng, scale=1e-3) for ty in BLOCK} if a.routing == "uniform" else pools
    d, hd = a.embd, a.head_dim

    w = gguf.GGUFWriter(a.out, "qwen3moe")
    sys.path.insert(0, os.path.dirname(__file__))
    from make_model import copy_tokenizer  # noqa: E402

    n_vocab = copy_tokenizer(w, os.path.join(LLAMA_CPP, "models", "ggml-vocab-qwen2.gguf"))
    w.add_name("tubali-test-qwen3-30b-a3b-shape")
    w.add_block_count(a.layers)
    w.add_context_length(a.ctx)
    w.add_embedding_length(d)
    w.add_feed_forward_length(6144)
    w.add_head_count(a.heads)
    w.add_head_count_kv(a.kv_heads)
    w.add_key_length(hd)
    w.add_value_length(hd)
    w.add_rope_freq_base(1000000.0)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_vocab_size(n_vocab)
    w.add_expert_count(a.experts)
    w.add_expert_used_count(a.used)
    w.add_expert_feed_forward_length(a.ff_exp)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q4_K_M)
    w.add_quantization_version(2)

    plan = []  # (name, numpy element shape, type or None for f32)

    def quant(name, shape, ty):
        plan.append((name, shape, ty))

    def f32(name, shape, kind):
        plan.append((name, shape, kind))

    quant("token_embd.weight", (n_vocab, d), Q.Q4_K)
    f32("output_norm.weight", (d,), "norm")
    quant("output.weight", (n_vocab, d), Q.Q6_K)
    for i in range(a.layers):
        p = f"blk.{i}."
        more = use_more_bits(i, a.layers)
        f32(p + "attn_norm.weight", (d,), "norm")
        quant(p + "attn_q.weight", (a.heads * hd, d), Q.Q4_K)
        quant(p + "attn_k.weight", (a.kv_heads * hd, d), Q.Q4_K)
        quant(p + "attn_v.weight", (a.kv_heads * hd, d), Q.Q6_K if more else Q.Q4_K)
        quant(p + "attn_output.weight", (d, a.heads * hd), Q.Q4_K)
        f32(p + "attn_q_norm.weight", (hd,), "norm")
        f32(p + "attn_k_norm.weight", (hd,), "norm")
        f32(p + "ffn_norm.weight", (d,), "norm")
        f32(p + "ffn_gate_inp.weight", (a.experts, d), "router")
        quant(p + "ffn_gate_exps.weight", (a.experts, a.ff_exp, d), Q.Q4_K)
        quant(p + "ffn_up_exps.weight", (a.experts, a.ff_exp, d), Q.Q4_K)
        quant(p + "ffn_down_exps.weight", (a.experts, d, a.ff_exp), Q.Q6_K if more else Q.Q4_K)

    def byte_shape(shape, ty):
        bs, size = BLOCK[ty]
        assert shape[-1] % bs == 0, f"{shape} is not a multiple of {bs}"
        return (*shape[:-1], shape[-1] // bs * size)

    total = 0
    for name, shape, ty in plan:
        if isinstance(ty, str):
            w.add_tensor_info(name, shape, np.dtype(np.float32), int(np.prod(shape)) * 4)
            total += int(np.prod(shape)) * 4
        else:
            bshape = byte_shape(shape, ty)
            nbytes = int(np.prod(bshape))
            w.add_tensor_info(name, bshape, np.dtype(np.uint8), nbytes, raw_dtype=ty)
            total += nbytes
    print(f"{len(plan)} tensors, {total / 2**30:.2f} GiB", flush=True)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    t0, done, offset = time.time(), 0, 0
    for name, shape, ty in plan:
        if ty == "norm":
            arr = (1.0 + rng.standard_normal(shape) * 0.05).astype(np.float32)
        elif ty == "router":
            arr = (rng.standard_normal(shape) * 0.05).astype(np.float32)
        else:
            bshape = byte_shape(shape, ty)
            n = int(np.prod(bshape))
            writes_residual = name.endswith("attn_output.weight") or name.endswith("ffn_down_exps.weight")
            pool = (quiet if writes_residual else pools)[ty]
            _, size = BLOCK[ty]
            # start at a different block each time so tensors don't all begin alike
            start = (offset % (len(pool) // size)) * size
            offset += 7919
            reps = (start + n) // len(pool) + 1
            arr = np.tile(pool, reps)[start:start + n].reshape(bshape) if reps > 1 else pool[start:start + n].reshape(bshape)
        w.write_tensor_data(arr)
        done += arr.nbytes
        if done * 20 // total != (done - arr.nbytes) * 20 // total:
            print(f"  {done / 2**30:6.2f} GiB  {time.time() - t0:5.0f}s", flush=True)
    w.close()
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 2**30:.2f} GiB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
