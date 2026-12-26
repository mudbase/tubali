//! Time the dot-product kernels: cargo run --release -p tubali-core --example kbench [n]
use std::time::Instant;
use tubali_core::ggml::GgmlType;
use tubali_core::quant::{self, act_kind, Act, QMat};

fn rb_bytes(w: &[u8], rows: usize) -> usize {
    w.len() / rows
}

fn main() {
    let n: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (rows, toks, reps) = (env("KB_ROWS", 512), env("KB_TOKS", 64), env("KB_REPS", 20));
    let mut seed = 1u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u8
    };
    let x: Vec<f32> = (0..toks * n).map(|i| ((i * 7919 % 1000) as f32 / 500.0) - 1.0).collect();
    let types: Vec<GgmlType> = match std::env::var("KB_TYPES") {
        Ok(v) => v
            .split(',')
            .map(|t| {
                (0..64u32)
                    .filter_map(GgmlType::from_u32)
                    .find(|g| g.name().eq_ignore_ascii_case(t.trim()))
                    .unwrap_or_else(|| panic!("unknown type {t}"))
            })
            .collect(),
        Err(_) => vec![GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q5_K],
    };
    for ty in types {
        let rb = ty.row_bytes(n).unwrap();
        let mut w: Vec<u8> = (0..rows * rb).map(|_| rnd()).collect();
        // keep the block scales finite and normal
        let (bs, ts) = (ty.block_size(), ty.type_size());
        for b in 0..rows * n / bs {
            let blk = &mut w[b * ts..(b + 1) * ts];
            match ty {
                GgmlType::Q4_K | GgmlType::Q5_K => blk[0..4].copy_from_slice(&[0, 0x20, 0, 0x20]),
                GgmlType::Q6_K => blk[ts - 2..].copy_from_slice(&[0, 0x20]),
                GgmlType::MXFP4 => blk[0] = 120,
                GgmlType::IQ1_M => {
                    for k in 0..4 {
                        blk[48 + 2 * k + 1] &= 0x0f;
                    }
                    blk[48 + 7] |= 0x20;
                }
                _ => blk[0..2].copy_from_slice(&[0, 0x20]),
            }
        }
        let m = QMat { ty, rows, cols: n, data: &w, packed: false };
        let mut act = Act::default();
        act.quantize(act_kind(ty).unwrap(), &x, toks, n);
        let dot = quant::dot_fn(ty).unwrap();
        let mut acc = 0f32;
        let t0 = Instant::now();
        for _ in 0..reps {
            for r in 0..rows {
                let wr = &w[r * rb..(r + 1) * rb];
                for t in 0..toks {
                    acc += unsafe { dot(n, wr.as_ptr(), act.row_ptr(t)) };
                }
            }
        }
        let calls = (reps * rows * toks) as f64;
        let ns = t0.elapsed().as_secs_f64() / calls * 1e9;
        // the same single-row kernel over 16x16 blocks of (rows, activations), as ggml does
        let t2 = Instant::now();
        for _ in 0..reps {
            for rb in (0..rows).step_by(16) {
                for tb in (0..toks).step_by(16) {
                    for r in rb..(rb + 16).min(rows) {
                        let wr = &w[r * rb.max(0) * 0 + r * rb_bytes(&w, rows)..];
                        let _ = wr;
                        for t in tb..(tb + 16).min(toks) {
                            acc += unsafe { dot(n, w.as_ptr().add(r * (w.len() / rows)), act.row_ptr(t)) };
                        }
                    }
                }
            }
        }
        let nsb = t2.elapsed().as_secs_f64() / calls * 1e9;
        // the same work through gemm, with 1 and 2 threads
        let mut g = Vec::new();
        for th in [1usize, 2] {
            let pool = tubali_core::pool::ThreadPool::new(th);
            let mut out = vec![0f32; toks * rows];
            let t1 = Instant::now();
            for _ in 0..reps {
                quant::gemm(&pool, &m, &act, &mut out, rows).unwrap();
            }
            g.push(t1.elapsed().as_secs_f64() / calls * 1e9);
        }
        println!(
            "tubali n={n} {:>5} dot {ns:6.1} ns/call (16x16 blocks {nsb:5.1})   gemm 1 thread {:6.1} ns/dot, 2 threads {:6.1} ns/dot ({:.2}x)  [{acc:.3e}]",
            ty.name(), g[0], g[1], g[0] / g[1]
        );
    }
}
