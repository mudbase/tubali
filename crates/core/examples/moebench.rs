//! Time a mixture-of-experts layer stack the way the engine runs it during a prompt:
//! cargo run --release -p tubali-core --example moebench
//!
//! Env: MB_LAYERS (24), MB_EXPERTS (32), MB_TOPK (8), MB_TOKS (256), MB_D (1024),
//! MB_FF (512), MB_REPS (3), MB_SKEW (1.1, Zipf exponent of expert popularity),
//! MB_THREADS (2), MB_TASKS (0 = one task per expert, else row chunks per expert).
use std::time::Instant;
use tubali_core::ggml::GgmlType;
use tubali_core::pool::SyncPtr;
use tubali_core::pool::ThreadPool;
use tubali_core::quant::{self, act_kind, gemm_rows, Act, QMat};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 42) as f64
    }
}

fn weights(rng: &mut Rng, ty: GgmlType, rows: usize, cols: usize) -> Vec<u8> {
    let rb = ty.row_bytes(cols).unwrap();
    let mut w: Vec<u8> = (0..rows * rb).map(|_| rng.next() as u8).collect();
    let (bs, ts) = (ty.block_size(), ty.type_size());
    for b in 0..rows * cols / bs {
        let blk = &mut w[b * ts..(b + 1) * ts];
        match ty {
            GgmlType::Q4_K | GgmlType::Q5_K => blk[0..4].copy_from_slice(&[0, 0x20, 0, 0x20]),
            GgmlType::Q6_K => blk[ts - 2..].copy_from_slice(&[0, 0x20]),
            _ => blk[0..2].copy_from_slice(&[0, 0x20]),
        }
    }
    w
}

fn main() {
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (layers, ne, topk, toks) =
        (env("MB_LAYERS", 24), env("MB_EXPERTS", 32), env("MB_TOPK", 8), env("MB_TOKS", 256));
    let (d, ff, reps, threads, tasks) =
        (env("MB_D", 1024), env("MB_FF", 512), env("MB_REPS", 3), env("MB_THREADS", 2), env("MB_TASKS", 0));
    let skew: f64 = std::env::var("MB_SKEW").ok().and_then(|v| v.parse().ok()).unwrap_or(1.1);
    let mut rng = Rng(7);

    // expert popularity: Zipf over a random order of experts, per layer
    let mut counts = vec![vec![0usize; ne]; layers];
    for c in counts.iter_mut() {
        let mut order: Vec<usize> = (0..ne).collect();
        for i in (1..ne).rev() {
            order.swap(i, (rng.next() % (i as u64 + 1)) as usize);
        }
        let p: Vec<f64> = (0..ne).map(|r| 1.0 / ((r + 1) as f64).powf(skew)).collect();
        for _ in 0..toks {
            let mut chosen = Vec::with_capacity(topk);
            while chosen.len() < topk.min(ne) {
                let tot: f64 = (0..ne).filter(|r| !chosen.contains(r)).map(|r| p[r]).sum();
                let mut x = rng.f() * tot;
                for r in 0..ne {
                    if chosen.contains(&r) {
                        continue;
                    }
                    x -= p[r];
                    if x <= 0.0 {
                        chosen.push(r);
                        break;
                    }
                }
            }
            for r in chosen {
                c[order[r]] += 1;
            }
        }
    }
    let mut all: Vec<usize> = counts.iter().flatten().copied().collect();
    all.sort_unstable();
    let top: usize = all.iter().rev().take(all.len() / 10).sum();
    println!(
        "{layers} layers, {ne} experts, top {topk}, {toks} tokens: per-expert rows min {} median {} max {}, top tenth share {:.2}",
        all[0],
        all[all.len() / 2],
        all[all.len() - 1],
        top as f64 / all.iter().sum::<usize>() as f64
    );

    let gate_ty = GgmlType::Q4_K;
    let down_ty = |l: usize| if l % 2 == 0 { GgmlType::Q6_K } else { GgmlType::Q4_K };
    let lw: Vec<[Vec<u8>; 3]> = (0..layers)
        .map(|l| {
            [
                weights(&mut rng, gate_ty, ne * ff, d),
                weights(&mut rng, gate_ty, ne * ff, d),
                weights(&mut rng, down_ty(l), ne * d, ff),
            ]
        })
        .collect();

    let slots = toks * topk;
    let xg: Vec<f32> = (0..slots * d).map(|i| ((i * 7919 % 1000) as f32 / 500.0) - 1.0).collect();
    let xh: Vec<f32> = (0..slots * ff).map(|i| ((i * 104729 % 1000) as f32 / 500.0) - 1.0).collect();
    let mut act_g = Act::default();
    act_g.quantize(act_kind(gate_ty).unwrap(), &xg, slots, d);
    let mut act_h: [Act; 2] = Default::default();
    act_h[0].quantize(act_kind(GgmlType::Q6_K).unwrap(), &xh, slots, ff);
    act_h[1].quantize(act_kind(GgmlType::Q4_K).unwrap(), &xh, slots, ff);
    let mut eg = vec![0f32; slots * ff];
    let mut eu = vec![0f32; slots * ff];
    let mut ey = vec![0f32; slots * d];
    let pool = ThreadPool::new(threads);
    let (pg, pu, py) = (SyncPtr::new(eg.as_mut_ptr()), SyncPtr::new(eu.as_mut_ptr()), SyncPtr::new(ey.as_mut_ptr()));

    let (mut tgu, mut tdn) = (0f64, 0f64);
    for rep in 0..=reps {
        let (mut a, mut b) = (0f64, 0f64);
        for (l, w) in lw.iter().enumerate() {
            let cnt = &counts[l];
            let start: Vec<usize> = cnt
                .iter()
                .scan(0, |s, &c| {
                    let v = *s;
                    *s += c;
                    Some(v)
                })
                .collect();
            let gate_dot = quant::dot_fn(gate_ty).unwrap();
            let down_dot = quant::dot_fn(down_ty(l)).unwrap();
            let gb = gate_ty.row_bytes(d).unwrap() * ff;
            let db = down_ty(l).row_bytes(ff).unwrap() * d;
            let split = |rows: usize| if tasks == 0 { 1 } else { tasks.min(rows / 16).max(1) };
            let t0 = Instant::now();
            let ng = split(ff);
            pool.run(ne * ng, &|task| {
                let (e, c) = (task / ng, task % ng);
                let (r0, r1) = (c * ff / ng, (c + 1) * ff / ng);
                let (a0, a1) = (start[e], start[e] + cnt[e]);
                let g = QMat { ty: gate_ty, rows: ff, cols: d, data: &w[0][e * gb..(e + 1) * gb], packed: false };
                let u = QMat { ty: gate_ty, rows: ff, cols: d, data: &w[1][e * gb..(e + 1) * gb], packed: false };
                gemm_rows(&g, &act_g, a0, a1, pg, ff, r0, r1, gate_dot);
                gemm_rows(&u, &act_g, a0, a1, pu, ff, r0, r1, gate_dot);
            });
            let t1 = Instant::now();
            let nd = split(d);
            let ah = &act_h[l % 2];
            pool.run(ne * nd, &|task| {
                let (e, c) = (task / nd, task % nd);
                let (r0, r1) = (c * d / nd, (c + 1) * d / nd);
                let (a0, a1) = (start[e], start[e] + cnt[e]);
                let m = QMat { ty: down_ty(l), rows: d, cols: ff, data: &w[2][e * db..(e + 1) * db], packed: false };
                gemm_rows(&m, ah, a0, a1, py, d, r0, r1, down_dot);
            });
            let t2 = Instant::now();
            a += (t1 - t0).as_secs_f64();
            b += (t2 - t1).as_secs_f64();
        }
        if rep > 0 {
            tgu += a;
            tdn += b;
        }
    }
    let (tgu, tdn) = (tgu / reps as f64, tdn / reps as f64);
    let dots = |rows: usize, cols: usize| (slots * rows * cols / 1024 * layers) as f64;
    println!(
        "gate+up {:.1} ms ({:.2} ns per 1024-dot)   down {:.1} ms ({:.2} ns)   total {:.1} ms = {:.0} tok/s for these layers",
        tgu * 1e3,
        tgu / dots(2 * ff, d) * 1e9,
        tdn * 1e3,
        tdn / dots(d, ff) * 1e9,
        (tgu + tdn) * 1e3,
        toks as f64 / (tgu + tdn)
    );
    std::hint::black_box((&eg, &eu, &ey));
}
