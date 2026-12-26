//! Time matrix-vector products the way generation runs them: one activation row, weights
//! streamed from memory (not cache), in expert-sized matrices.
//!   cargo run --release -p tubali-core --example gemvbench [cols] [rows_per_matrix]
use std::time::Instant;
use tubali_core::ggml::GgmlType;
use tubali_core::quant::{self, act_kind, Act, QMat};

fn main() {
    let cols: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let mrows: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(512);
    let total_bytes: usize = std::env::var("GB_BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(512usize << 20);
    let mut seed = 1u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u8
    };
    let x: Vec<f32> = (0..cols).map(|i| ((i * 7919 % 1000) as f32 / 500.0) - 1.0).collect();
    for ty in [GgmlType::Q4_K, GgmlType::Q6_K] {
        let rb = ty.row_bytes(cols).unwrap();
        let mbytes = rb * mrows;
        let nmat = total_bytes / mbytes;
        let mut w: Vec<u8> = (0..nmat * mbytes).map(|_| rnd()).collect();
        let (bs, ts) = (ty.block_size(), ty.type_size());
        for b in 0..nmat * mrows * cols / bs {
            let blk = &mut w[b * ts..(b + 1) * ts];
            match ty {
                GgmlType::Q4_K => blk[0..4].copy_from_slice(&[0, 0x20, 0, 0x20]),
                _ => blk[ts - 2..].copy_from_slice(&[0, 0x20]),
            }
        }
        let mut act = Act::default();
        act.quantize(act_kind(ty).unwrap(), &x, 1, cols);
        let mut out = vec![0f32; mrows];
        for th in [1usize, 2] {
            let pool = tubali_core::pool::ThreadPool::new(th);
            // warm up, then time two passes over all matrices
            // passes over all matrices per trial: enough for ~50 ms
            let passes = ((50usize << 20) / (nmat * mbytes)).max(1);
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = Instant::now();
                for _ in 0..passes {
                    for m in 0..nmat {
                        let q = QMat { ty, rows: mrows, cols, data: &w[m * mbytes..(m + 1) * mbytes], packed: false };
                        quant::gemm(&pool, &q, &act, &mut out, mrows).unwrap();
                    }
                }
                best = best.min(t.elapsed().as_secs_f64() / passes as f64);
            }
            let rows = (nmat * mrows) as f64;
            println!(
                "{:>5} cols={cols} matrices of {mrows} rows, {th} thread(s): {:6.1} ns/row, {:5.1} GB/s",
                ty.name(),
                best / rows * 1e9,
                (nmat * mbytes) as f64 / best / 1e9
            );
        }
    }
}
