use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use tubali_core::ggml::GgmlType;
use tubali_core::quant::{self, act_kind, Act, QMat};
fn main() {
    let (rows, n, toks) = (512usize, 1024usize, 64usize);
    let ty = GgmlType::Q4_K;
    let rb = ty.row_bytes(n).unwrap();
    let mut w = vec![0u8; rows * rb];
    for (i, b) in w.iter_mut().enumerate() {
        *b = (i * 31 % 251) as u8;
    }
    for b in 0..rows * n / 256 {
        w[b * 144..b * 144 + 4].copy_from_slice(&[0, 0x20, 0, 0x20]);
    }
    let x: Vec<f32> = (0..toks * n).map(|i| ((i * 7919 % 1000) as f32 / 500.0) - 1.0).collect();
    let mut act = Act::new();
    act.quantize(act_kind(ty).unwrap(), &x, toks, n);
    let m = QMat { ty, rows, cols: n, data: &w, packed: false };
    let dot = quant::dot_fn(ty).unwrap();
    for th in [1usize, 2] {
        let pool = tubali_core::pool::ThreadPool::new(th);
        let mut out = vec![0f32; toks * rows];
        let outp = tubali_core::pool::SyncPtr::new(out.as_mut_ptr());
        let main_id = std::thread::current().id();
        let on_main = AtomicUsize::new(0);
        let total = AtomicUsize::new(0);
        let t = Instant::now();
        for _ in 0..20 {
            pool.run_ranges(rows, 8, &|a, b| {
                total.fetch_add(1, Ordering::Relaxed);
                if std::thread::current().id() == main_id {
                    on_main.fetch_add(1, Ordering::Relaxed);
                }
                quant::gemm_rows(&m, &act, 0, toks, outp, rows, a, b, dot);
            });
        }
        let t2 = Instant::now();
        for _ in 0..20 {
            quant::gemm(&pool, &m, &act, &mut out, rows).unwrap();
        }
        println!("   quant::gemm with {th} threads: {:.1} ms", t2.elapsed().as_secs_f64() * 1000.0);
        println!(
            "threads {th}: {:.1} ms, tasks on caller {}/{}",
            t.elapsed().as_secs_f64() * 1000.0,
            on_main.load(Ordering::Relaxed),
            total.load(Ordering::Relaxed)
        );
    }
}
