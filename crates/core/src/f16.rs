//! Half precision and bfloat16 conversions.

use std::sync::OnceLock;

fn table() -> &'static [f32] {
    static T: OnceLock<Box<[f32]>> = OnceLock::new();
    T.get_or_init(|| (0..=u16::MAX).map(f16_to_f32_exact).collect::<Vec<_>>().into_boxed_slice())
}

/// IEEE half to f32, exact, without lookup tables.
pub fn f16_to_f32_exact(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut e: i32 = 127 - 15 + 1;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (sign << 31) | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (mant << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// IEEE half to f32 through a 256 KiB lookup table.
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    // SAFETY: the table has exactly 65536 entries.
    unsafe { *table().get_unchecked(h as usize) }
}

/// f32 to IEEE half with round to nearest even.
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rounded = (m + half - 1 + ((m >> shift) & 1)) >> shift;
        return sign | rounded as u16;
    }
    let mut h = ((e as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

#[inline(always)]
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

pub fn f32_to_bf16(f: f32) -> u16 {
    let x = f.to_bits();
    if f.is_nan() {
        return ((x >> 16) as u16) | 0x40;
    }
    ((x + 0x7fff + ((x >> 16) & 1)) >> 16) as u16
}

/// Convert a run of halves to f32.
pub fn f16_slice_to_f32(src: &[u16], dst: &mut [f32]) {
    assert!(dst.len() >= src.len());
    let n = src.len();
    let mut i = 0;
    #[cfg(target_arch = "x86_64")]
    if crate::simd_x86() {
        // SAFETY: feature checked above; bounds kept by the loop condition.
        unsafe {
            use std::arch::x86_64::*;
            while i + 8 <= n {
                let h = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), cvtph(h));
                i += 8;
            }
        }
    }
    while i < n {
        dst[i] = f16_to_f32(src[i]);
        i += 1;
    }
}

/// Convert a run of f32 to halves (round to nearest even).
pub fn f32_slice_to_f16(src: &[f32], dst: &mut [u16]) {
    assert!(dst.len() >= src.len());
    let n = src.len();
    let mut i = 0;
    #[cfg(target_arch = "x86_64")]
    if crate::simd_x86() {
        // SAFETY: feature checked above; bounds kept by the loop condition.
        unsafe {
            use std::arch::x86_64::*;
            while i + 8 <= n {
                let v = _mm256_loadu_ps(src.as_ptr().add(i));
                let h = cvtps_ph(v);
                _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, h);
                i += 8;
            }
        }
    }
    while i < n {
        dst[i] = f32_to_f16(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c,avx")]
#[inline]
unsafe fn cvtph(h: std::arch::x86_64::__m128i) -> std::arch::x86_64::__m256 {
    std::arch::x86_64::_mm256_cvtph_ps(h)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c,avx")]
#[inline]
unsafe fn cvtps_ph(v: std::arch::x86_64::__m256) -> std::arch::x86_64::__m128i {
    std::arch::x86_64::_mm256_cvtps_ph::<{ std::arch::x86_64::_MM_FROUND_TO_NEAREST_INT }>(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_round_trip_all_values() {
        for h in 0..=u16::MAX {
            let f = f16_to_f32_exact(h);
            if f.is_nan() {
                assert!(f16_to_f32(h).is_nan());
                continue;
            }
            assert_eq!(f32_to_f16(f), h, "h={h:#06x} f={f}");
            assert_eq!(f16_to_f32(h).to_bits(), f.to_bits());
        }
    }

    #[test]
    fn half_rounding_matches_hardware() {
        let mut s = 0x1234_5678u32;
        let mut src = Vec::new();
        for _ in 0..100_000 {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let f = f32::from_bits(s);
            if f.is_finite() {
                src.push(f);
            }
        }
        src.extend_from_slice(&[0.0, -0.0, 1e-8, 6.1e-5, 65504.0, 65520.0, 1e9, -3.14159]);
        let mut hw = vec![0u16; src.len()];
        f32_slice_to_f16(&src, &mut hw);
        for (i, &f) in src.iter().enumerate() {
            assert_eq!(f32_to_f16(f), hw[i], "f={f:e}");
        }
    }

    #[test]
    fn bf16_basics() {
        assert_eq!(bf16_to_f32(f32_to_bf16(1.0)), 1.0);
        assert_eq!(bf16_to_f32(f32_to_bf16(-2.5)), -2.5);
        assert!((bf16_to_f32(f32_to_bf16(3.14159)) - 3.14159).abs() < 0.02);
    }
}
