//! Time the dot-product kernels: cargo run --release -p tubali-core --example kbench [n]
use std::time::Instant;
use tubali_core::ggml::GgmlType;
use tubali_core::quant::{self, act_kind, Act, QMat};

fn main() {
    let n: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let (rows, toks, reps) = (512usize, 64usize, 20usize);
    let mut seed = 1u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u8
    };
    let x: Vec<f32> = (0..toks * n).map(|i| ((i * 7919 % 1000) as f32 / 500.0) - 1.0).collect();
    for ty in [GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q5_K] {
        let rb = ty.row_bytes(n).unwrap();
        let mut w: Vec<u8> = (0..rows * rb).map(|_| rnd()).collect();
        // keep the block scales finite and normal
        let (bs, ts) = (ty.block_size(), ty.type_size());
        for b in 0..rows * n / bs {
            let blk = &mut w[b * ts..(b + 1) * ts];
            match ty {
                GgmlType::Q4_K | GgmlType::Q5_K => blk[0..4].copy_from_slice(&[0, 0x20, 0, 0x20]),
                GgmlType::Q6_K => blk[ts - 2..].copy_from_slice(&[0, 0x20]),
                _ => blk[0..2].copy_from_slice(&[0, 0x20]),
            }
        }
        let m = QMat { ty, rows, cols: n, data: &w };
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
            "tubali n={n} {:>5} dot {ns:6.1} ns/call   gemm 1 thread {:6.1} ns/dot, 2 threads {:6.1} ns/dot ({:.2}x)  [{acc:.3e}]",
            ty.name(), g[0], g[1], g[0] / g[1]
        );
    }
}
