//! Core building blocks of the Tubali runtime.
//!
//! * [`gguf`]: a bounds-checked reader for GGUF model files, including split files.
//! * [`quant`]: ggml block formats, dequantization and dot products (scalar and AVX2).
//! * [`pool`]: a small thread pool tuned for the many short parallel loops of decoding.
//! * [`sys`]: Linux helpers for memory, pressure stall information, I/O priority and direct I/O.

pub mod aligned;
pub mod f16;
pub mod ggml;
pub mod gguf;
pub mod pool;
pub mod quant;
pub mod sys;

pub use ggml::GgmlType;

/// Error type shared by the core crate.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Format(String),
    Unsupported(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Format(s) => write!(f, "invalid model file: {s}"),
            Error::Unsupported(s) => write!(f, "unsupported: {s}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// CPU features the kernels care about, detected once.
#[derive(Clone, Copy, Debug)]
pub struct CpuFeatures {
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    /// AVX-512 F + BW (TUBALI_NO_AVX512=1 turns it off).
    pub avx512bw: bool,
    /// AVX-512 VNNI + VL on top of the above (TUBALI_NO_VNNI=1 turns it off).
    pub vnni: bool,
    /// Intel AMX tiles with int8 products, enabled by the kernel for this process
    /// (TUBALI_NO_AMX=1 turns it off).
    pub amx: bool,
}

/// Whether the CPU has AMX tiles with int8 products and Linux lets this process use them.
#[cfg(target_arch = "x86_64")]
fn amx_available() -> bool {
    let max = std::arch::x86_64::__cpuid(0).eax;
    if max < 7 {
        return false;
    }
    let l7 = std::arch::x86_64::__cpuid_count(7, 0);
    let tile = l7.edx & (1 << 24) != 0;
    let int8 = l7.edx & (1 << 25) != 0;
    if !(tile && int8) {
        return false;
    }
    // The tile data state is off until the process asks for it (Linux 5.16 and later):
    // arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA).
    #[cfg(target_os = "linux")]
    {
        const ARCH_REQ_XCOMP_PERM: libc::c_long = 0x1023;
        const XFEATURE_XTILEDATA: libc::c_long = 18;
        // SAFETY: a plain system call with integer arguments.
        unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) == 0 }
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

pub fn cpu_features() -> CpuFeatures {
    use std::sync::OnceLock;
    static F: OnceLock<CpuFeatures> = OnceLock::new();
    *F.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            let disabled = std::env::var("TUBALI_NO_SIMD").map(|v| v == "1").unwrap_or(false);
            let no512 = std::env::var("TUBALI_NO_AVX512").map(|v| v == "1").unwrap_or(false);
            let novnni = std::env::var("TUBALI_NO_VNNI").map(|v| v == "1").unwrap_or(false);
            let noamx = std::env::var("TUBALI_NO_AMX").map(|v| v == "1").unwrap_or(false);
            let avx512bw = !disabled
                && !no512
                && std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw");
            let vnni = avx512bw
                && !novnni
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512vnni");
            CpuFeatures {
                avx2: !disabled && std::arch::is_x86_feature_detected!("avx2"),
                fma: !disabled && std::arch::is_x86_feature_detected!("fma"),
                f16c: !disabled && std::arch::is_x86_feature_detected!("f16c"),
                avx512bw,
                vnni,
                // the AMX kernels finish with AVX-512 (and use the VNNI kernels' helpers)
                amx: vnni && !noamx && amx_available(),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            CpuFeatures { avx2: false, fma: false, f16c: false, avx512bw: false, vnni: false, amx: false }
        }
    })
}

/// True when the AVX2 + FMA + F16C kernels can run.
pub fn simd_x86() -> bool {
    let f = cpu_features();
    f.avx2 && f.fma && f.f16c
}

/// True when the AVX-512 versions of the batch kernels can run as well.
pub fn simd_x86_512() -> bool {
    simd_x86() && cpu_features().avx512bw
}

/// True when the AVX-512 VNNI batch kernels can run (integer dot products in one instruction).
pub fn simd_x86_vnni() -> bool {
    simd_x86_512() && cpu_features().vnni
}

/// True when the AMX batch kernels can run (Intel Xeon 4th generation and later).
pub fn simd_x86_amx() -> bool {
    simd_x86_vnni() && cpu_features().amx
}
