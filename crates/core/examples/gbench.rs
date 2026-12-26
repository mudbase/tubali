//! Time batch matrix products only: cargo run --release -p tubali-core --example gbench
//! GB_TYPE=Q4_K GB_ROWS=12288 GB_COLS=1536 GB_TOKS=512 GB_REPS=10 GB_THREADS=1
use std::time::Instant;
use tubali_core::ggml::GgmlType;
use tubali_core::quant::{self, act_kind, Act, QMat};

fn main() {
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (rows, n, toks, reps, threads) =
        (env("GB_ROWS", 12288), env("GB_COLS", 1536), env("GB_TOKS", 512), env("GB_REPS", 10), env("GB_THREADS", 1));
    let tyname = std::env::var("GB_TYPE").unwrap_or_else(|_| "Q4_K".into());
    let ty = (0..64u32).filter_map(GgmlType::from_u32).find(|g| g.name().eq_ignore_ascii_case(&tyname)).expect("type");
    let mut seed = 7u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u8
    };
    let rb = ty.row_bytes(n).unwrap();
    let mut w: Vec<u8> = (0..rows * rb).map(|_| rnd()).collect();
    let (bs, ts) = (ty.block_size(), ty.type_size());
    for b in 0..rows * n / bs {
        let blk = &mut w[b * ts..(b + 1) * ts];
        match ty {
            GgmlType::Q4_K | GgmlType::Q5_K => blk[0..4].copy_from_slice(&[0, 0x20, 0, 0x20]),
            GgmlType::Q6_K => blk[ts - 2..].copy_from_slice(&[0, 0x20]),
            _ => blk[0..2].copy_from_slice(&[0, 0x20]),
        }
    }
    let x: Vec<f32> = (0..toks * n).map(|i| ((i * 7919 % 1000) as f32 / 500.0) - 1.0).collect();
    // several copies of the weights, used in turn, so they come from memory as in a model
    let copies = env("GB_MATS", 1);
    let ws: Vec<Vec<u8>> =
        (0..copies).map(|k| if k == 0 { w.clone() } else { w.iter().map(|b| b.wrapping_add(0)).collect() }).collect();
    let mats: Vec<QMat> = ws.iter().map(|w| QMat { ty, rows, cols: n, data: w, packed: false }).collect();
    let m = mats[0];
    let mut act = Act::default();
    act.quantize(act_kind(ty).unwrap(), &x, toks, n);
    let pool = tubali_core::pool::ThreadPool::new(threads);
    let ldo = rows + env("GB_LDO_PAD", 0);
    let mut outv = vec![0f32; toks * ldo + 16];
    let off = outv.as_ptr().align_offset(64) + env("GB_MISALIGN", 0);
    let out = &mut outv[off..off + toks * ldo];
    quant::gemm(&pool, &m, &act, out, ldo).unwrap();
    let fresh = env("GB_FRESH", 0) != 0;
    let mut t_q = 0.0;
    let t = Instant::now();
    for rep in 0..reps {
        let m = mats[rep % copies];
        if fresh {
            let tq = Instant::now();
            act.quantize(act_kind(ty).unwrap(), &x, toks, n);
            t_q += tq.elapsed().as_secs_f64();
        }
        quant::gemm(&pool, &m, &act, out, ldo).unwrap();
    }
    let _ = t_q;
    let s = (t.elapsed().as_secs_f64() - t_q) / reps as f64;
    let macs = (rows * n * toks) as f64;
    println!(
        "{} {rows}x{n} x {toks} tokens, {threads} threads: {:.2} ms, {:.0} GMAC/s ({:.0} per thread)  [{:.3e}]",
        ty.name(),
        s * 1e3,
        macs / s / 1e9,
        macs / s / 1e9 / threads as f64,
        out.iter().map(|v| *v as f64).sum::<f64>()
    );
}
