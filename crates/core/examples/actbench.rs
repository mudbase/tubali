//! Time the expert activation step (SiLU(gate) * up, then Q8_K quantization).
use std::time::Instant;
use tubali_core::quant::{self, act_row_bytes, ActKind};
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
fn main() {
    let (slots, ff) = (2048usize, 512usize);
    let g: Vec<f32> = (0..slots * ff).map(|i| ((i * 7919 % 1000) as f32 / 100.0) - 5.0).collect();
    let u: Vec<f32> = (0..slots * ff).map(|i| ((i * 104729 % 1000) as f32 / 500.0) - 1.0).collect();
    let hb = act_row_bytes(ActKind::Q8K, ff);
    let mut out = vec![0u8; slots * hb];
    let mut h = vec![0f32; ff];
    for _ in 0..3 {
        let t0 = Instant::now();
        for s in 0..slots {
            for i in 0..ff {
                h[i] = silu(g[s * ff + i]) * u[s * ff + i];
            }
        }
        let t1 = Instant::now();
        for s in 0..slots {
            quant::quantize_into(ActKind::Q8K, &h, &mut out[s * hb..(s + 1) * hb]);
        }
        let t2 = Instant::now();
        println!(
            "silu {:.2} ms ({:.2} ns/value), quantize {:.2} ms ({:.2} ns/value)",
            (t1 - t0).as_secs_f64() * 1e3,
            (t1 - t0).as_secs_f64() * 1e9 / (slots * ff) as f64,
            (t2 - t1).as_secs_f64() * 1e3,
            (t2 - t1).as_secs_f64() * 1e9 / (slots * ff) as f64
        );
    }
    std::hint::black_box(&out);
}
