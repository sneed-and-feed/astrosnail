//! Isolated hardware SIMD / `core::arch` leaf kernels for `astrosnail_rs`.
//!
//! All public entry points accept safe Rust values or slices so that [`crate::safe_core`]
//! compiles under `#![forbid(unsafe_code)]`.
//!
//! Hardware-specific intrinsics are strictly gated by explicit `target_feature`
//! (`#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]` and
//! `#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]`).

/// Hardware-accelerated `f32` square root (`x <= 0.0 -> 0.0`, non-finite preserved).
#[inline(always)]
pub fn fast_sqrt(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: `sse2` target feature is statically verified by `cfg(target_feature = "sse2")`.
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)))
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    {
        let xd = x as f64;
        let mut guess = f64::from_bits((xd.to_bits() >> 1) + (1023u64 << 51));
        for _ in 0..6 {
            guess = 0.5 * (guess + xd / guess);
        }
        guess as f32
    }
}

/// Hardware-accelerated `f64` square root (`x <= 0.0 -> 0.0`, non-finite preserved).
#[inline(always)]
pub fn fast_sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: `sse2` target feature is statically verified by `cfg(target_feature = "sse2")`.
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)))
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    {
        let mut guess = f64::from_bits((x.to_bits() >> 1) + (1023u64 << 51));
        for _ in 0..6 {
            guess = 0.5 * (guess + x / guess);
        }
        guess
    }
}

/// AVX2 8-wide centered 3x3 Sobel gradient magnitude interior row leaf.
///
/// # Safety
/// - `avx2` target feature must be available (enforced statically by `cfg(target_feature = "avx2")`).
/// - `row_m1`, `row_0`, `row_p1`, and `out_row` must all have length `>= w` with `w >= 10`.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn sobel_row_avx2(
    row_m1: &[f32],
    row_0: &[f32],
    row_p1: &[f32],
    out_row: &mut [f32],
    w: usize,
) -> usize {
    use core::arch::x86_64::*;

    let r_m1 = row_m1.as_ptr();
    let r_0 = row_0.as_ptr();
    let r_p1 = row_p1.as_ptr();
    let dst = out_row.as_mut_ptr();

    let two = _mm256_set1_ps(2.0);
    let eighth = _mm256_set1_ps(0.125);
    let mut x = 1usize;

    // Loop invariant: `x + 8 < w` => highest read index is `(x + 1) + 7 = x + 8 < w`,
    // and highest write index is `x + 7 < w - 1`.
    while x + 8 < w {
        let r_m1_m1 = _mm256_loadu_ps(r_m1.add(x - 1));
        let r_m1_0 = _mm256_loadu_ps(r_m1.add(x));
        let r_m1_p1 = _mm256_loadu_ps(r_m1.add(x + 1));

        let r_0_m1 = _mm256_loadu_ps(r_0.add(x - 1));
        let r_0_p1 = _mm256_loadu_ps(r_0.add(x + 1));

        let r_p1_m1 = _mm256_loadu_ps(r_p1.add(x - 1));
        let r_p1_0 = _mm256_loadu_ps(r_p1.add(x));
        let r_p1_p1 = _mm256_loadu_ps(r_p1.add(x + 1));

        let p1_sum = _mm256_add_ps(_mm256_add_ps(r_p1_m1, _mm256_mul_ps(two, r_p1_0)), r_p1_p1);
        let m1_sum = _mm256_add_ps(_mm256_add_ps(r_m1_m1, _mm256_mul_ps(two, r_m1_0)), r_m1_p1);
        let gy = _mm256_mul_ps(eighth, _mm256_sub_ps(p1_sum, m1_sum));

        let p1_x = _mm256_add_ps(_mm256_add_ps(r_m1_p1, _mm256_mul_ps(two, r_0_p1)), r_p1_p1);
        let m1_x = _mm256_add_ps(_mm256_add_ps(r_m1_m1, _mm256_mul_ps(two, r_0_m1)), r_p1_m1);
        let gx = _mm256_mul_ps(eighth, _mm256_sub_ps(p1_x, m1_x));

        let mag = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(gx, gx), _mm256_mul_ps(gy, gy)));
        _mm256_storeu_ps(dst.add(x), mag);

        x += 8;
    }
    x
}

/// Safe centered 3x3 Sobel gradient magnitude for one interior row (`1..(w - 1)`),
/// dispatching to AVX2 when statically enabled and portable scalar otherwise.
#[inline]
pub fn sobel_row_magnitude_f32(
    row_m1: &[f32],
    row_0: &[f32],
    row_p1: &[f32],
    out_row: &mut [f32],
) {
    let w = out_row.len();
    if w < 3 || row_m1.len() < w || row_0.len() < w || row_p1.len() < w {
        return;
    }

    let mut x = 1usize;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        if w >= 10 {
            // SAFETY: `avx2` is statically enabled and slice lengths are checked `>= w >= 10`.
            x = unsafe { sobel_row_avx2(row_m1, row_0, row_p1, out_row, w) };
        }
    }

    while x < w - 1 {
        let ym1_xm1 = row_m1[x - 1];
        let ym1_x0 = row_m1[x];
        let ym1_xp1 = row_m1[x + 1];

        let y0_xm1 = row_0[x - 1];
        let y0_xp1 = row_0[x + 1];

        let yp1_xm1 = row_p1[x - 1];
        let yp1_x0 = row_p1[x];
        let yp1_xp1 = row_p1[x + 1];

        let gy = 0.125f32
            * ((yp1_xm1 + 2.0 * yp1_x0 + yp1_xp1) - (ym1_xm1 + 2.0 * ym1_x0 + ym1_xp1));
        let gx = 0.125f32
            * ((ym1_xp1 + 2.0 * y0_xp1 + yp1_xp1) - (ym1_xm1 + 2.0 * y0_xm1 + yp1_xm1));
        out_row[x] = fast_sqrt(gx * gx + gy * gy);
        x += 1;
    }
}
