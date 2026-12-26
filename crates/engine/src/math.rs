//! exp, ln and friends from basic arithmetic only, so every CPU and C library gives the
//! same bits. The system's expf, log1pf and tanhf can differ in the last place between
//! x86 and ARM, which would break the promise that a model gives the same logits on both.

const LN2_HI: f64 = 0.693_147_180_369_123_8;
const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;

/// e^x for |x| below about 700, to a few units in the last place of an f64.
pub fn exp(x: f64) -> f64 {
    if x < -700.0 {
        return 0.0;
    }
    let x = x.min(700.0);
    let k = (x * std::f64::consts::LOG2_E).round_ties_even();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    // |r| <= 0.35: Taylor terms to r^14
    let mut term = 1.0;
    let mut sum = 1.0;
    for i in 1..=14 {
        term = term * r / i as f64;
        sum += term;
    }
    sum * f64::from_bits(((k as i64 + 1023) as u64) << 52)
}

/// ln(x) for x > 0, to a few units in the last place of an f64.
pub fn ln(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    // ln m = 2 atanh(s), s = (m - 1) / (m + 1), |s| < 0.172
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut term = s;
    let mut sum = s;
    for i in 1..=10 {
        term *= s2;
        sum += term / (2 * i + 1) as f64;
    }
    (e as f64 * LN2_HI + 2.0 * sum) + e as f64 * LN2_LO
}

/// e^x in f32 (computed in f64, then rounded).
#[inline]
pub fn expf(x: f32) -> f32 {
    exp(x as f64) as f32
}

/// 1 / (1 + e^-x).
#[inline]
pub fn sigmoidf(x: f32) -> f32 {
    (1.0 / (1.0 + exp(-(x as f64)))) as f32
}

/// tanh(x).
#[inline]
pub fn tanhf(x: f32) -> f32 {
    let x = x as f64;
    if x.abs() > 20.0 {
        return x.signum() as f32;
    }
    let e = exp(2.0 * x);
    ((e - 1.0) / (e + 1.0)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delta::log_decay;

    #[test]
    fn own_exp_and_ln_are_accurate() {
        for i in -2000..2000 {
            let x = i as f64 * 0.0173;
            let (a, b) = (exp(x), x.exp());
            assert!(((a - b) / b).abs() < 1e-14, "exp({x}) = {a}, not {b}");
            let y = 1.0 + (i + 2000) as f64 * 0.731;
            let (a, b) = (ln(y), y.ln());
            assert!((a - b).abs() < 1e-14 * b.abs().max(1.0), "ln({y}) = {a}, not {b}");
        }
        // softplus as the model uses it, against the system's
        for i in -400..400 {
            let x = i as f32 * 0.05;
            let want = x.exp().ln_1p();
            let got = log_decay(x, 0.0, 1.0);
            assert!((got - want).abs() <= 2.0 * f32::EPSILON * want.max(1e-3), "{x}: {got} vs {want}");
        }
    }

    #[test]
    fn f32_helpers_match_the_system_closely() {
        for i in -3000..3000 {
            let x = i as f32 * 0.01;
            assert!((expf(x) - x.exp()).abs() <= 2.0 * f32::EPSILON * x.exp());
            assert!((sigmoidf(x) - 1.0 / (1.0 + (-x).exp())).abs() <= 4.0 * f32::EPSILON);
            assert!((tanhf(x) - x.tanh()).abs() <= 4.0 * f32::EPSILON);
        }
    }
}
