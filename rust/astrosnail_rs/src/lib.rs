//! `astrosnail_rs`: Allocation-free `#![no_std]` Rust SIMD & C-ABI universal arena library.
//!
//! Grounded in machine-checked formal proofs (Theorems 2.1–2.9 in `formalization/OcclusionTriad.lean`):
//! 1. Skew-Symmetric Bilinear Triad Operator in `so(8)` with exact tangent orthogonality
//!    and spherical retraction (Theorems 2.1–2.4).
//! 2. 2D Axial RoPE Medoid Relative Invariance & Patch-Averaging Attenuation (Theorem 2.5).
//! 3. Multi-step unrolled Slow-Fast spherical triad cascade with `0.000e+00` radial drift (Theorem 2.6).
//! 4. Beltrami exterior curl + 3-point discrete Morse innovation gate with 1-sample causal
//!    deferral and deterministic 256-sample strided stack MAD floor (Theorem 2.7).
//! 5. `SO(6)` Kelvin-Mandel tidal rotor with `<= 1.14e-13` trace conservation in `f64` / `<= 1.0e-7` in `f32` (Theorem 2.7).
//! 6. Matrix-free 3D cosmic web Z-slab tomography with closed-form `W1^marg` transport and Step-0 void homotopy retraction.
//! 7. Force-free Beltrami jet solver with `0.000e+00` radial flux escape over 16 Poincare steps.
//! 8. Pairwise byte-disjoint, 64-byte aligned static arena `< 1.50 MB` fixed SRAM (`1,012,352 B`) with zero heap allocations.
//!
//! All computational logic lives in [`safe_core`] under `#![forbid(unsafe_code)]`; hardware SIMD
//! leaves are isolated in [`simd`]; this crate root provides thin, defensively validated C-ABI FFI shims.

#![cfg_attr(not(any(feature = "std", test)), no_std)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]

#[cfg(all(
    not(feature = "std"),
    not(test),
    not(feature = "external-panic-handler")
))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    unsafe {
        core::arch::asm!("ud2", options(noreturn, nomem, nostack));
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("brk #1", options(noreturn, nomem, nostack));
    }
    #[cfg(target_arch = "wasm32")]
    {
        core::arch::wasm32::unreachable();
    }
    #[cfg(not(any(
        target_arch = "x86",
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    )))]
    loop {
        core::hint::spin_loop();
    }
}

#[cfg(all(
    not(feature = "std"),
    not(test),
    not(feature = "external-panic-handler"),
    not(windows),
    not(target_arch = "wasm32")
))]
#[export_name = "rust_eh_personality"]
pub extern "C" fn rust_eh_personality() {}

#[cfg(all(not(feature = "std"), not(test), target_vendor = "apple"))]
#[link(name = "System")]
extern "C" {}

#[cfg(any(feature = "std", test))]
extern crate std;

pub mod safe_core;
mod simd;

use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::mem::size_of;

pub use safe_core::{
    abs_f32, abs_f64, bessel_j0_f64, bessel_j1_f64, exact_sphere_norm_ulp_polish, fast_exp_f64,
    fast_sqrt, fast_sqrt_f64, trig_cos_f64, trig_sin_f64, ulp_add, AstroSnailArena,
    AstroSnailMorseState, AstroSnailTelemetry, ASTROSNAIL_ARENA_TOTAL_BYTES,
    ASTROSNAIL_COSMIC_VOXELS, ASTROSNAIL_GRID_X, ASTROSNAIL_GRID_Y, ASTROSNAIL_GRID_Z,
    ASTROSNAIL_MAX_MEDOIDS, ASTROSNAIL_MAX_PIXELS, ASTROSNAIL_MAX_SKEWERS,
    ASTROSNAIL_MORSE_CONFIRMED_TRANSIENT, ASTROSNAIL_MORSE_GLINT_REJECTED,
    ASTROSNAIL_MORSE_NOMINAL, ASTROSNAIL_MORSE_PENDING_IMPULSE, ASTROSNAIL_RING_BUFFER_FRAMES,
    ASTROSNAIL_RING_BUFFER_SIZE, ASTROSNAIL_ROPE_FEAT_DIM, ASTROSNAIL_ROTOR_SO6_DIM,
    ASTROSNAIL_SO8_DIM, ASTROSNAIL_SO8_TENSOR_SIZE, ASTROSNAIL_SPATIAL_DIM,
    ASTROSNAIL_Z_SLAB_CHUNK,
};

// ============================================================================
// Global Static Arena (.bss, 64-byte aligned, exact 1,012,352 B C-ABI contract)
// ============================================================================

const _: () = assert!(core::mem::size_of::<AstroSnailArena>() == 1_012_352);
const _: () = assert!(core::mem::align_of::<AstroSnailArena>() == 64);
const _: () = assert!(core::mem::offset_of!(AstroSnailTelemetry, cosmic_ray_spike_recovery_rate) == 8);

#[repr(C, align(64))]
struct GlobalArenaCell(UnsafeCell<AstroSnailArena>);

// SAFETY: Single-owner C-ABI static arena; caller is responsible for synchronizing cross-thread access.
unsafe impl Sync for GlobalArenaCell {}

static GLOBAL_ARENA: GlobalArenaCell = GlobalArenaCell(UnsafeCell::new(AstroSnailArena::new()));

// ============================================================================
// FFI Defensive Boundary Helpers
// ============================================================================

#[inline(always)]
fn byte_ranges_overlap(a_addr: usize, a_bytes: usize, b_addr: usize, b_bytes: usize) -> bool {
    if a_bytes == 0 || b_bytes == 0 {
        return false;
    }
    a_addr < b_addr.saturating_add(b_bytes) && b_addr < a_addr.saturating_add(a_bytes)
}

#[inline(always)]
fn checked_byte_len<T>(count: usize) -> Option<usize> {
    let bytes = count.checked_mul(size_of::<T>())?;
    if bytes <= isize::MAX as usize {
        Some(bytes)
    } else {
        None
    }
}

#[inline(always)]
fn ptr_aligned_or_null<T>(ptr: *const T) -> bool {
    ptr.is_null() || ptr.is_aligned()
}

#[inline(always)]
fn ptr_mut_aligned_or_null<T>(ptr: *mut T) -> bool {
    ptr.is_null() || ptr.is_aligned()
}

// ============================================================================
// Arena Lifecycle & Global Accessors (4 C-ABI Symbols)
// ============================================================================

#[no_mangle]
pub extern "C" fn astrosnail_arena_size_bytes() -> usize {
    ASTROSNAIL_ARENA_TOTAL_BYTES
}

/// Initializes the universal static arena.
///
/// # Safety
/// `arena_ptr` must be a valid, 64-byte aligned pointer pointing to at least
/// `arena_bytes` bytes of writable memory.
#[no_mangle]
pub unsafe extern "C" fn astrosnail_arena_init(arena_ptr: *mut c_void, arena_bytes: usize) -> i32 {
    if arena_ptr.is_null() || arena_bytes < ASTROSNAIL_ARENA_TOTAL_BYTES {
        return -1;
    }
    if !(arena_ptr as usize).is_multiple_of(64) {
        return -2;
    }
    let p = arena_ptr as *mut u8;
    core::ptr::write_bytes(p, 0, ASTROSNAIL_ARENA_TOTAL_BYTES);
    let arena = &mut *(arena_ptr as *mut AstroSnailArena);
    safe_core::apply_arena_defaults(arena);
    0
}

/// Resets the universal static arena to initial zero state.
///
/// # Safety
/// `arena_ptr` must point to a valid, initialized, 64-byte-aligned `AstroSnailArena` (or null).
#[no_mangle]
pub unsafe extern "C" fn astrosnail_arena_reset(arena_ptr: *mut c_void) {
    if arena_ptr.is_null() {
        return;
    }
    let _ = astrosnail_arena_init(arena_ptr, ASTROSNAIL_ARENA_TOTAL_BYTES);
}

/// Returns a pointer to the global static arena.
///
/// # Safety
/// Caller must ensure safe, synchronized access across threads when dereferencing.
#[no_mangle]
pub unsafe extern "C" fn astrosnail_arena_global() -> *mut AstroSnailArena {
    GLOBAL_ARENA.0.get()
}

// ============================================================================
// Operator 1: Beltrami Exterior Curl, Discrete Morse Gate, & MAD Floor (3 C-ABI Symbols)
// ============================================================================

/// Computes spatial MAD floor over 256 strided samples.
///
/// # Safety
/// `salience` must point to a 4-byte-aligned buffer of at least `total_pixels` floats.
/// If `clock_mask` is non-null, it must point to a buffer of at least `total_pixels` bytes.
#[no_mangle]
pub unsafe extern "C" fn compute_spatial_mad_floor_256_c(
    salience: *const f32,
    clock_mask: *const u8,
    total_pixels: usize,
) -> f32 {
    if salience.is_null() || !salience.is_aligned() || total_pixels == 0 {
        return 0.0;
    }
    if checked_byte_len::<f32>(total_pixels).is_none() {
        return 0.0;
    }
    let sal_slice = core::slice::from_raw_parts(salience, total_pixels);
    let mask_opt = if clock_mask.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts(clock_mask, total_pixels))
    };
    safe_core::compute_spatial_mad_floor_256(sal_slice, mask_opt)
}

/// Beltrami exterior curl, discrete Morse gate, and MAD floor operator.
///
/// # Safety
/// `curr_frame` and `out_salience` must point to valid, non-overlapping, 4B-aligned buffers of
/// `width * height` floats. Optional `clock_mask`, `out_spikes`, and `out_mad_floor` must be
/// properly aligned and non-overlapping with writable outputs.
#[no_mangle]
pub unsafe extern "C" fn beltrami_morse_transient_gate_f32(
    curr_frame: *const f32,
    _prev_frame: *const f32,
    clock_mask: *const u8,
    height: i32,
    width: i32,
    out_salience: *mut f32,
    out_spikes: *mut u8,
    out_mad_floor: *mut f32,
) -> i32 {
    if curr_frame.is_null()
        || !curr_frame.is_aligned()
        || out_salience.is_null()
        || !out_salience.is_aligned()
        || !ptr_mut_aligned_or_null(out_mad_floor)
        || height <= 0
        || width <= 0
    {
        return -1;
    }
    let h = height as usize;
    let w = width as usize;
    let Some(total) = h.checked_mul(w) else {
        return -1;
    };
    let Some(f32_bytes) = checked_byte_len::<f32>(total) else {
        return -1;
    };

    let curr_addr = curr_frame as usize;
    let sal_addr = out_salience as usize;
    if byte_ranges_overlap(curr_addr, f32_bytes, sal_addr, f32_bytes) {
        return -1;
    }
    if !clock_mask.is_null() && byte_ranges_overlap(clock_mask as usize, total, sal_addr, f32_bytes) {
        return -1;
    }
    if !out_spikes.is_null() {
        let spk_addr = out_spikes as usize;
        if byte_ranges_overlap(spk_addr, total, sal_addr, f32_bytes)
            || byte_ranges_overlap(spk_addr, total, curr_addr, f32_bytes)
            || (!clock_mask.is_null() && byte_ranges_overlap(spk_addr, total, clock_mask as usize, total))
        {
            return -1;
        }
    }

    let curr_slice = core::slice::from_raw_parts(curr_frame, total);
    let mask_opt = if clock_mask.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts(clock_mask, total))
    };
    let sal_slice = core::slice::from_raw_parts_mut(out_salience, total);
    let spikes_opt = if out_spikes.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(out_spikes, total))
    };

    match safe_core::beltrami_morse_transient_gate(curr_slice, mask_opt, h, w, sal_slice, spikes_opt) {
        Ok(mad_floor) => {
            if !out_mad_floor.is_null() {
                *out_mad_floor = mad_floor;
            }
            0
        }
        Err(rc) => rc,
    }
}

/// 1D discrete Morse innovation step with causal deferral.
///
/// # Safety
/// `state` must point to a valid, 8B-aligned `AstroSnailMorseState`.
/// `out_gate_status` and `out_update_applied`, if non-null, must be 4B-aligned and non-overlapping with `state`.
#[no_mangle]
pub unsafe extern "C" fn morse_transient_gate_step_1d_f32(
    state: *mut AstroSnailMorseState,
    val: f32,
    timestamp: f64,
    out_gate_status: *mut i32,
    out_update_applied: *mut u32,
) -> i32 {
    if state.is_null()
        || !state.is_aligned()
        || !ptr_mut_aligned_or_null(out_gate_status)
        || !ptr_mut_aligned_or_null(out_update_applied)
    {
        return -1;
    }
    let st_addr = state as usize;
    let st_bytes = size_of::<AstroSnailMorseState>();
    if !out_gate_status.is_null()
        && byte_ranges_overlap(st_addr, st_bytes, out_gate_status as usize, size_of::<i32>())
    {
        return -1;
    }
    if !out_update_applied.is_null()
        && byte_ranges_overlap(st_addr, st_bytes, out_update_applied as usize, size_of::<u32>())
    {
        return -1;
    }

    let (status, applied) = safe_core::morse_transient_gate_step_1d(&mut *state, val, timestamp);
    if !out_gate_status.is_null() {
        *out_gate_status = status;
    }
    if !out_update_applied.is_null() {
        *out_update_applied = applied;
    }
    0
}

// ============================================================================
// Operator 2: Ephemeris Clock / Nope Content Splitter (1 C-ABI Symbol)
// ============================================================================

/// Ephemeris Clock / Nope split operator.
///
/// # Safety
/// `flux_stream` and `out_nope_residual` must be 4B-aligned buffers of `length` floats;
/// `out_clock_mask` must point to `length` bytes; outputs must not overlap inputs or each other.
#[no_mangle]
pub unsafe extern "C" fn ephemeris_clock_nope_split_f32(
    flux_stream: *const f32,
    length: i32,
    threshold: f32,
    out_clock_mask: *mut u8,
    out_nope_residual: *mut f32,
) -> i32 {
    if flux_stream.is_null()
        || !flux_stream.is_aligned()
        || out_clock_mask.is_null()
        || out_nope_residual.is_null()
        || !out_nope_residual.is_aligned()
        || length <= 0
    {
        return -1;
    }
    let n = length as usize;
    let Some(f32_bytes) = checked_byte_len::<f32>(n) else {
        return -1;
    };
    let in_addr = flux_stream as usize;
    let mask_addr = out_clock_mask as usize;
    let res_addr = out_nope_residual as usize;
    if byte_ranges_overlap(in_addr, f32_bytes, res_addr, f32_bytes)
        || byte_ranges_overlap(in_addr, f32_bytes, mask_addr, n)
        || byte_ranges_overlap(mask_addr, n, res_addr, f32_bytes)
    {
        return -1;
    }

    let flux = core::slice::from_raw_parts(flux_stream, n);
    let mask = core::slice::from_raw_parts_mut(out_clock_mask, n);
    let residual = core::slice::from_raw_parts_mut(out_nope_residual, n);
    match safe_core::ephemeris_clock_nope_split(flux, threshold, mask, residual) {
        Ok(()) => 0,
        Err(rc) => rc,
    }
}

// ============================================================================
// Operator 3: so(8) Crowded-Field Astrometry Triad Cascade (3 C-ABI Symbols)
// ============================================================================

/// Single step of `so(C)` skew-symmetric triad update.
///
/// # Safety
/// `u`, `v`, and `out_v` must be 4B-aligned arrays of `dim` floats (`1..=64`); optional `w`
/// must be 4B-aligned with `dim^3` floats; `out_v` must not overlap `u`, `v`, or `w`.
#[no_mangle]
pub unsafe extern "C" fn so8_skew_triad_step_f32(
    u: *const f32,
    v: *const f32,
    w: *const f32,
    dim: i32,
    gamma: f32,
    out_v: *mut f32,
) -> i32 {
    if u.is_null()
        || !u.is_aligned()
        || v.is_null()
        || !v.is_aligned()
        || !ptr_aligned_or_null(w)
        || out_v.is_null()
        || !out_v.is_aligned()
        || dim <= 0
        || dim > 64
    {
        return -1;
    }
    let d = dim as usize;
    let vec_bytes = d * size_of::<f32>();
    let out_addr = out_v as usize;
    if byte_ranges_overlap(u as usize, vec_bytes, out_addr, vec_bytes)
        || byte_ranges_overlap(v as usize, vec_bytes, out_addr, vec_bytes)
    {
        return -1;
    }
    let w_opt = if w.is_null() {
        None
    } else {
        let w_len = d * d * d;
        let w_bytes = w_len * size_of::<f32>();
        if byte_ranges_overlap(w as usize, w_bytes, out_addr, vec_bytes) {
            return -1;
        }
        Some(core::slice::from_raw_parts(w, w_len))
    };

    let u_slice = core::slice::from_raw_parts(u, d);
    let v_slice = core::slice::from_raw_parts(v, d);
    let out_slice = core::slice::from_raw_parts_mut(out_v, d);
    match safe_core::so8_skew_triad_step(u_slice, v_slice, w_opt, d, gamma, out_slice) {
        Ok(()) => 0,
        Err(rc) => rc,
    }
}

/// Multi-step unrolled Slow-Fast `so(8)` astrometry triad cascade.
///
/// # Safety
/// `u_seq` must be 4B-aligned with `n_steps * 8` floats; `v0` and `out_v` must be 4B-aligned
/// arrays of 8 floats (aliasing `out_v == v0` is safe); optional `out_radial_drift` must be 4B-aligned.
#[no_mangle]
pub unsafe extern "C" fn so8_astrometry_triad_cascade_f32(
    u_seq: *const f32,
    n_steps: i32,
    v0: *const f32,
    coupling: f32,
    out_v: *mut f32,
    out_radial_drift: *mut f32,
) -> i32 {
    if u_seq.is_null()
        || !u_seq.is_aligned()
        || v0.is_null()
        || !v0.is_aligned()
        || out_v.is_null()
        || !out_v.is_aligned()
        || !ptr_mut_aligned_or_null(out_radial_drift)
        || n_steps <= 0
        || !coupling.is_finite()
    {
        return -1;
    }
    let steps = n_steps as usize;
    let Some(u_len) = steps.checked_mul(ASTROSNAIL_SO8_DIM) else {
        return -1;
    };
    if checked_byte_len::<f32>(u_len).is_none() {
        return -1;
    }

    // Copy 8-element v0 onto stack so in-place `out_v == v0` is aliasing-safe
    let mut v0_arr = [0.0f32; 8];
    core::ptr::copy_nonoverlapping(v0, v0_arr.as_mut_ptr(), 8);
    let u_slice = core::slice::from_raw_parts(u_seq, u_len);

    match safe_core::so8_astrometry_triad_cascade(u_slice, steps, &v0_arr, coupling) {
        Ok((v_res, drift)) => {
            core::ptr::copy_nonoverlapping(v_res.as_ptr(), out_v, 8);
            if !out_radial_drift.is_null() {
                *out_radial_drift = drift;
            }
            0
        }
        Err(rc) => rc,
    }
}

/// Attributes causal progenitors via transition matrix contingency ratios.
///
/// # Safety
/// `transition_matrix` must be 4B-aligned with `n_objects^2` floats; `out_is_generator` (`n_objects`
/// bytes) and `out_contingency_ratios` (4B-aligned, `n_objects` floats) must not overlap inputs or each other.
#[no_mangle]
pub unsafe extern "C" fn attribute_causal_progenitors_f32(
    transition_matrix: *const f32,
    n_objects: i32,
    threshold: f32,
    out_is_generator: *mut u8,
    out_contingency_ratios: *mut f32,
) -> i32 {
    if transition_matrix.is_null()
        || !transition_matrix.is_aligned()
        || out_is_generator.is_null()
        || out_contingency_ratios.is_null()
        || !out_contingency_ratios.is_aligned()
        || n_objects <= 0
    {
        return -1;
    }
    let n = n_objects as usize;
    let Some(mat_len) = n.checked_mul(n) else {
        return -1;
    };
    let Some(mat_bytes) = checked_byte_len::<f32>(mat_len) else {
        return -1;
    };
    let Some(ratio_bytes) = checked_byte_len::<f32>(n) else {
        return -1;
    };
    let mat_addr = transition_matrix as usize;
    let gen_addr = out_is_generator as usize;
    let rat_addr = out_contingency_ratios as usize;
    if byte_ranges_overlap(mat_addr, mat_bytes, gen_addr, n)
        || byte_ranges_overlap(mat_addr, mat_bytes, rat_addr, ratio_bytes)
        || byte_ranges_overlap(gen_addr, n, rat_addr, ratio_bytes)
    {
        return -1;
    }

    let mat = core::slice::from_raw_parts(transition_matrix, mat_len);
    let is_gen = core::slice::from_raw_parts_mut(out_is_generator, n);
    let ratios = core::slice::from_raw_parts_mut(out_contingency_ratios, n);
    match safe_core::attribute_causal_progenitors(mat, n, threshold, is_gen, ratios) {
        Ok(()) => 0,
        Err(rc) => rc,
    }
}

// ============================================================================
// Operator 4: 3D Cosmic-Web Z-Slab Tomography & Void Core Relaxation (3 C-ABI Symbols)
// ============================================================================

/// Relaxes 3D cosmic web density grid across Z-slabs.
///
/// # Safety
/// All pointers must be 4B-aligned, non-null, sized per `n_skewers`, `z_chunk`, `y_dim`, `x_dim`,
/// and output slabs must not overlap inputs or each other.
#[no_mangle]
pub unsafe extern "C" fn cosmic_web_zslab_relax_f32(
    skewer_flux: *const f32,
    skewer_coords: *const i32,
    n_skewers: i32,
    z_chunk: i32,
    y_dim: i32,
    x_dim: i32,
    out_delta_slab: *mut f32,
    out_phi_slab: *mut f32,
) -> i32 {
    if skewer_flux.is_null()
        || !skewer_flux.is_aligned()
        || skewer_coords.is_null()
        || !skewer_coords.is_aligned()
        || out_delta_slab.is_null()
        || !out_delta_slab.is_aligned()
        || out_phi_slab.is_null()
        || !out_phi_slab.is_aligned()
    {
        return -1;
    }
    if n_skewers <= 0
        || n_skewers > ASTROSNAIL_MAX_SKEWERS as i32
        || z_chunk <= 0
        || z_chunk > ASTROSNAIL_GRID_Z as i32
        || y_dim <= 0
        || x_dim <= 0
    {
        return -1;
    }
    let n = n_skewers as usize;
    let z_len = z_chunk as usize;
    let y_len = y_dim as usize;
    let x_len = x_dim as usize;

    let flux_len = n * z_len;
    let coords_len = n * 2;
    let Some(total_voxels) = z_len.checked_mul(y_len).and_then(|v| v.checked_mul(x_len)) else {
        return -1;
    };
    let Some(slab_bytes) = checked_byte_len::<f32>(total_voxels) else {
        return -1;
    };
    let flux_bytes = flux_len * size_of::<f32>();
    let coords_bytes = coords_len * size_of::<i32>();

    let f_addr = skewer_flux as usize;
    let c_addr = skewer_coords as usize;
    let d_addr = out_delta_slab as usize;
    let p_addr = out_phi_slab as usize;
    if byte_ranges_overlap(d_addr, slab_bytes, p_addr, slab_bytes)
        || byte_ranges_overlap(d_addr, slab_bytes, f_addr, flux_bytes)
        || byte_ranges_overlap(d_addr, slab_bytes, c_addr, coords_bytes)
        || byte_ranges_overlap(p_addr, slab_bytes, f_addr, flux_bytes)
        || byte_ranges_overlap(p_addr, slab_bytes, c_addr, coords_bytes)
    {
        return -1;
    }

    let flux = core::slice::from_raw_parts(skewer_flux, flux_len);
    let coords = core::slice::from_raw_parts(skewer_coords, coords_len);
    let delta_slab = core::slice::from_raw_parts_mut(out_delta_slab, total_voxels);
    let phi_slab = core::slice::from_raw_parts_mut(out_phi_slab, total_voxels);

    match safe_core::cosmic_web_zslab_relax(
        flux, coords, n, z_len, y_len, x_len, delta_slab, phi_slab,
    ) {
        Ok(()) => 0,
        Err(rc) => rc,
    }
}

/// Detects Jordan cavity topological void cores in 3D density grid.
///
/// # Safety
/// `density` (4B-aligned) and `out_void_mask` must point to non-overlapping buffers of
/// `z_dim * y_dim * x_dim` elements.
#[no_mangle]
pub unsafe extern "C" fn detect_jordan_cavity_cores_f32(
    density: *const f32,
    z_dim: i32,
    y_dim: i32,
    x_dim: i32,
    threshold: f32,
    out_void_mask: *mut u8,
) -> i32 {
    if density.is_null()
        || !density.is_aligned()
        || out_void_mask.is_null()
        || z_dim <= 0
        || y_dim <= 0
        || x_dim <= 0
    {
        return -1;
    }
    let z_len = z_dim as usize;
    let y_len = y_dim as usize;
    let x_len = x_dim as usize;
    let Some(total) = z_len.checked_mul(y_len).and_then(|v| v.checked_mul(x_len)) else {
        return -1;
    };
    let Some(dens_bytes) = checked_byte_len::<f32>(total) else {
        return -1;
    };
    if byte_ranges_overlap(density as usize, dens_bytes, out_void_mask as usize, total) {
        return -1;
    }

    let dens = core::slice::from_raw_parts(density, total);
    let mask = core::slice::from_raw_parts_mut(out_void_mask, total);
    match safe_core::detect_jordan_cavity_cores(dens, z_len, y_len, x_len, threshold, mask) {
        Ok(()) => 0,
        Err(rc) => rc,
    }
}

/// Retracts cosmic void step-0 homotopy.
///
/// # Safety
/// `density` and `out_density` must be 4B-aligned, non-overlapping buffers of `total_voxels` floats;
/// optional `void_mask` must point to `total_voxels` bytes not overlapping `out_density`.
#[no_mangle]
pub unsafe extern "C" fn retract_void_step0_homotopy_f32(
    density: *const f32,
    void_mask: *const u8,
    total_voxels: i32,
    out_density: *mut f32,
) -> i32 {
    if density.is_null()
        || !density.is_aligned()
        || out_density.is_null()
        || !out_density.is_aligned()
        || total_voxels <= 0
    {
        return -1;
    }
    let n = total_voxels as usize;
    let Some(f32_bytes) = checked_byte_len::<f32>(n) else {
        return -1;
    };
    let out_addr = out_density as usize;
    if byte_ranges_overlap(density as usize, f32_bytes, out_addr, f32_bytes) {
        return -1;
    }
    if !void_mask.is_null() && byte_ranges_overlap(void_mask as usize, n, out_addr, f32_bytes) {
        return -1;
    }

    let dens = core::slice::from_raw_parts(density, n);
    let mask_opt = if void_mask.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts(void_mask, n))
    };
    let out = core::slice::from_raw_parts_mut(out_density, n);
    match safe_core::retract_void_step0_homotopy(dens, mask_opt, out) {
        Ok(()) => 0,
        Err(rc) => rc,
    }
}

// ============================================================================
// Operator 5: SO(6) Kelvin-Mandel Rotor & Force-Free Beltrami Jet (4 C-ABI Symbols)
// ============================================================================

/// `SO(6)` Kelvin-Mandel rotor in `f64`.
///
/// # Safety
/// `r_so3` (9 `f64`), `c_base` (36 `f64`), `m_so6_out` (36 `f64`), `c_rot_out` (36 `f64`), and
/// optional `trace_residual_out` must be 8B-aligned; `m_so6_out` and `c_rot_out` must not overlap.
#[no_mangle]
pub unsafe extern "C" fn so6_kelvin_mandel_rotor_f64(
    r_so3: *const f64,
    c_base: *const f64,
    m_so6_out: *mut f64,
    c_rot_out: *mut f64,
    trace_residual_out: *mut f64,
) -> i32 {
    if r_so3.is_null()
        || !r_so3.is_aligned()
        || c_base.is_null()
        || !c_base.is_aligned()
        || m_so6_out.is_null()
        || !m_so6_out.is_aligned()
        || c_rot_out.is_null()
        || !c_rot_out.is_aligned()
        || !ptr_mut_aligned_or_null(trace_residual_out)
    {
        return -1;
    }
    let mat_bytes = 36 * size_of::<f64>();
    if byte_ranges_overlap(m_so6_out as usize, mat_bytes, c_rot_out as usize, mat_bytes) {
        return -1;
    }

    // Copy fixed-size inputs to stack before writing outputs (aliasing-safe for c_rot_out == c_base)
    let mut r_arr = [0.0f64; 9];
    let mut c_arr = [0.0f64; 36];
    core::ptr::copy_nonoverlapping(r_so3, r_arr.as_mut_ptr(), 9);
    core::ptr::copy_nonoverlapping(c_base, c_arr.as_mut_ptr(), 36);

    let (m_out, c_out, res) = safe_core::so6_kelvin_mandel_rotor_f64_eval(&r_arr, &c_arr);
    core::ptr::copy_nonoverlapping(m_out.as_ptr(), m_so6_out, 36);
    core::ptr::copy_nonoverlapping(c_out.as_ptr(), c_rot_out, 36);
    if !trace_residual_out.is_null() {
        *trace_residual_out = res;
    }
    0
}

/// `SO(6)` Kelvin-Mandel rotor in `f32`.
///
/// # Safety
/// `r_so3` (9 `f32`), `c_base` (36 `f32`), `m_so6_out` (36 `f32`), `c_rot_out` (36 `f32`), and
/// optional `trace_residual_out` must be 4B-aligned; `m_so6_out` and `c_rot_out` must not overlap.
#[no_mangle]
pub unsafe extern "C" fn so6_kelvin_mandel_rotor_f32(
    r_so3: *const f32,
    c_base: *const f32,
    m_so6_out: *mut f32,
    c_rot_out: *mut f32,
    trace_residual_out: *mut f32,
) -> i32 {
    if r_so3.is_null()
        || !r_so3.is_aligned()
        || c_base.is_null()
        || !c_base.is_aligned()
        || m_so6_out.is_null()
        || !m_so6_out.is_aligned()
        || c_rot_out.is_null()
        || !c_rot_out.is_aligned()
        || !ptr_mut_aligned_or_null(trace_residual_out)
    {
        return -1;
    }
    let mat_bytes = 36 * size_of::<f32>();
    if byte_ranges_overlap(m_so6_out as usize, mat_bytes, c_rot_out as usize, mat_bytes) {
        return -1;
    }

    let mut r_arr = [0.0f32; 9];
    let mut c_arr = [0.0f32; 36];
    core::ptr::copy_nonoverlapping(r_so3, r_arr.as_mut_ptr(), 9);
    core::ptr::copy_nonoverlapping(c_base, c_arr.as_mut_ptr(), 36);

    let (m_out, c_out, res) = safe_core::so6_kelvin_mandel_rotor_f32_eval(&r_arr, &c_arr);
    core::ptr::copy_nonoverlapping(m_out.as_ptr(), m_so6_out, 36);
    core::ptr::copy_nonoverlapping(c_out.as_ptr(), c_rot_out, 36);
    if !trace_residual_out.is_null() {
        *trace_residual_out = res;
    }
    0
}

/// Solves force-free Beltrami jet with Poincare field-line integration.
///
/// # Safety
/// `boundary_flux` (`y_dim * x_dim` floats) and `out_b_field` (`3 * z_dim * y_dim * x_dim` floats)
/// must be 4B-aligned and non-overlapping; optional `out_radial_flux_escape` must be 4B-aligned.
#[no_mangle]
pub unsafe extern "C" fn solve_beltrami_jet_poincare_f32(
    boundary_flux: *const f32,
    z_dim: i32,
    y_dim: i32,
    x_dim: i32,
    mu: f32,
    steps: i32,
    out_b_field: *mut f32,
    out_radial_flux_escape: *mut f32,
) -> i32 {
    if boundary_flux.is_null()
        || !boundary_flux.is_aligned()
        || out_b_field.is_null()
        || !out_b_field.is_aligned()
        || !ptr_mut_aligned_or_null(out_radial_flux_escape)
        || z_dim <= 0
        || y_dim <= 0
        || x_dim <= 0
    {
        return -1;
    }
    let z_len = z_dim as usize;
    let y_len = y_dim as usize;
    let x_len = x_dim as usize;
    let Some(total_2d) = y_len.checked_mul(x_len) else {
        return -1;
    };
    let Some(total_b) = z_len.checked_mul(total_2d).and_then(|v| v.checked_mul(3)) else {
        return -1;
    };
    let Some(in_bytes) = checked_byte_len::<f32>(total_2d) else {
        return -1;
    };
    let Some(out_bytes) = checked_byte_len::<f32>(total_b) else {
        return -1;
    };
    if byte_ranges_overlap(boundary_flux as usize, in_bytes, out_b_field as usize, out_bytes) {
        return -1;
    }

    let n_steps = steps.max(1) as usize;
    let flux = core::slice::from_raw_parts(boundary_flux, total_2d);
    let b_out = core::slice::from_raw_parts_mut(out_b_field, total_b);

    match safe_core::solve_beltrami_jet_poincare(flux, z_len, y_len, x_len, mu, n_steps, b_out) {
        Ok(escape) => {
            if !out_radial_flux_escape.is_null() {
                *out_radial_flux_escape = escape;
            }
            0
        }
        Err(rc) => rc,
    }
}

/// Integrates a single Poincare step for Beltrami jet.
///
/// # Safety
/// `out_x`, `out_y`, and `out_z` must point to valid, 4B-aligned writable `f32` locations.
#[no_mangle]
pub unsafe extern "C" fn beltrami_jet_poincare_step_f32(
    x_in: f32,
    y_in: f32,
    z_in: f32,
    b0: f32,
    mu: f32,
    ds: f32,
    x0: f32,
    y0: f32,
    r0: f32,
    out_x: *mut f32,
    out_y: *mut f32,
    out_z: *mut f32,
) -> i32 {
    if out_x.is_null()
        || !out_x.is_aligned()
        || out_y.is_null()
        || !out_y.is_aligned()
        || out_z.is_null()
        || !out_z.is_aligned()
    {
        return -1;
    }
    match safe_core::beltrami_jet_poincare_step(x_in, y_in, z_in, b0, mu, ds, x0, y0, r0) {
        Ok([fx, fy, fz]) => {
            *out_x = fx;
            *out_y = fy;
            *out_z = fz;
            0
        }
        Err(rc) => rc,
    }
}

// ============================================================================
// Unit Tests (Verification Invariants)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use safe_core::eval_norm_sq_slice;

    #[test]
    fn test_arena_geometry_and_alignments() {
        assert_eq!(core::mem::size_of::<AstroSnailArena>(), ASTROSNAIL_ARENA_TOTAL_BYTES);
        assert_eq!(core::mem::align_of::<AstroSnailArena>(), 64);
        assert!(core::mem::size_of::<AstroSnailArena>() <= 1_572_864);

        assert_eq!(core::mem::offset_of!(AstroSnailArena, spatial_input), 0);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, spatial_prev), 65_536);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, salience_map), 131_072);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, curl_buffer), 196_608);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, ring_buffer), 262_144);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, mask_clock), 786_432);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, mask_nope), 802_816);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, mask_spike), 819_200);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, cosmic_density), 835_584);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, cosmic_phi), 909_312);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, cosmic_void_mask), 983_040);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, skewer_flux), 1_001_472);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, skewer_coords), 1_003_520);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, triad_tensor_w), 1_003_776);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, cascade_w_rec), 1_005_824);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, medoid_coords_yx), 1_007_872);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, medoid_features), 1_008_128);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, causal_transition), 1_008_896);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, rotor_so6_m), 1_011_200);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, rotor_c_base), 1_011_520);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, rotor_c_rot), 1_011_840);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, morse_state), 1_012_160);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, telemetry), 1_012_224);
        assert_eq!(core::mem::offset_of!(AstroSnailArena, step_counter), 1_012_288);
    }

    #[test]
    fn test_ulp_polish_exact_zero_drift_and_sparsity() {
        let mut v = [0.25f32, 0.0f32, 0.5f32, 0.0f32, 0.75f32, -0.1f32, 0.0f32, 0.3f32];
        let target_sq = eval_norm_sq_slice(&v);
        v[0] = ulp_add(v[0], 1);
        exact_sphere_norm_ulp_polish(&mut v, target_sq);
        let final_sq = eval_norm_sq_slice(&v);
        assert_eq!(abs_f32(final_sq - target_sq), 0.0);
        assert_eq!(v[1], 0.0);
        assert_eq!(v[3], 0.0);
        assert_eq!(v[6], 0.0);
    }

    #[test]
    fn test_so8_cascade_zero_radial_drift() {
        let u_seq = [0.1f32; 16 * 8];
        let v0 = [0.35355339f32; 8];
        let mut v_out = [0.0f32; 8];
        let mut drift = 0.0f32;

        unsafe {
            let rc = so8_astrometry_triad_cascade_f32(
                u_seq.as_ptr(),
                16,
                v0.as_ptr(),
                0.15,
                v_out.as_mut_ptr(),
                &mut drift,
            );
            assert_eq!(rc, 0);
            assert_eq!(drift, 0.0);
        }
    }

    #[test]
    fn test_so6_kelvin_mandel_trace_conservation() {
        let r3 = [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0];
        let mut c_base = [0.0f64; 36];
        for i in 0..6 {
            c_base[i * 6 + i] = (i + 1) as f64 * 2.5;
        }

        let mut m_out = [0.0f64; 36];
        let mut c_rot = [0.0f64; 36];
        let mut res = 0.0f64;

        unsafe {
            let rc = so6_kelvin_mandel_rotor_f64(
                r3.as_ptr(),
                c_base.as_ptr(),
                m_out.as_mut_ptr(),
                c_rot.as_mut_ptr(),
                &mut res,
            );
            assert_eq!(rc, 0);
            assert!(res <= 1.14e-13, "trace residual {} > 1.14e-13", res);
        }
    }

    #[test]
    fn test_morse_glitch_rejection_state_machine() {
        let mut state = AstroSnailMorseState {
            sigma_thresh: 4.0,
            variance: 1.0,
            noise_std: 1.0,
            ..Default::default()
        };

        let mut status = 0i32;
        let mut update_applied = 0u32;

        unsafe {
            morse_transient_gate_step_1d_f32(&mut state, 10.0, 1.0, &mut status, &mut update_applied);
            assert_eq!(status, ASTROSNAIL_MORSE_NOMINAL);
            assert_eq!(update_applied, 1);

            morse_transient_gate_step_1d_f32(&mut state, 20.0, 2.0, &mut status, &mut update_applied);
            assert_eq!(status, ASTROSNAIL_MORSE_PENDING_IMPULSE);
            assert_eq!(update_applied, 0);

            morse_transient_gate_step_1d_f32(&mut state, 10.1, 3.0, &mut status, &mut update_applied);
            assert_eq!(status, ASTROSNAIL_MORSE_GLINT_REJECTED);
            assert_eq!(update_applied, 0);
            assert_eq!(state.glint_rejected_count, 1);
        }
    }

    #[test]
    fn test_cosmic_web_zslab_defensive_bounds_and_null_checks() {
        let f = [0.0f32; 16 * 32];
        let c = [0i32; 16 * 2];
        let mut d = [0.0f32; 16 * 24 * 24];
        let mut p = [0.0f32; 16 * 24 * 24];

        unsafe {
            assert_eq!(
                cosmic_web_zslab_relax_f32(
                    core::ptr::null(),
                    c.as_ptr(),
                    4,
                    16,
                    24,
                    24,
                    d.as_mut_ptr(),
                    p.as_mut_ptr()
                ),
                -1
            );
            assert_eq!(
                cosmic_web_zslab_relax_f32(
                    f.as_ptr(),
                    c.as_ptr(),
                    -1,
                    16,
                    24,
                    24,
                    d.as_mut_ptr(),
                    p.as_mut_ptr()
                ),
                -1
            );
            assert_eq!(
                cosmic_web_zslab_relax_f32(
                    f.as_ptr(),
                    c.as_ptr(),
                    4,
                    -1,
                    24,
                    24,
                    d.as_mut_ptr(),
                    p.as_mut_ptr()
                ),
                -1
            );
            assert_eq!(
                cosmic_web_zslab_relax_f32(
                    f.as_ptr(),
                    c.as_ptr(),
                    20,
                    16,
                    24,
                    24,
                    d.as_mut_ptr(),
                    p.as_mut_ptr()
                ),
                -1
            );
            assert_eq!(
                cosmic_web_zslab_relax_f32(
                    f.as_ptr(),
                    c.as_ptr(),
                    4,
                    64,
                    24,
                    24,
                    d.as_mut_ptr(),
                    p.as_mut_ptr()
                ),
                -1
            );
            let (nz, ny, nx) = if cfg!(miri) { (4, 4, 4) } else { (16, 24, 24) };
            assert_eq!(
                cosmic_web_zslab_relax_f32(
                    f.as_ptr(),
                    c.as_ptr(),
                    4,
                    nz,
                    ny,
                    nx,
                    d.as_mut_ptr(),
                    p.as_mut_ptr()
                ),
                0
            );
        }
    }

    #[test]
    fn test_ffi_defensive_null_alignment_overlap_and_nan_boundaries() {
        #[repr(align(64))]
        struct AlignedScratch([u8; 512]);
        let mut raw = AlignedScratch([0u8; 512]);
        let base = raw.0.as_mut_ptr();
        let mis_f32 = unsafe { base.add(1) as *mut f32 };
        let mis_f64 = unsafe { base.add(1) as *mut f64 };
        let mis_morse = unsafe { base.add(1) as *mut AstroSnailMorseState };

        let mut buf_f32 = [1.0f32; 64];
        let mut buf_u8 = [0u8; 64];
        let r3_64 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut c6_64 = [0.0f64; 36];
        let mut m6_64 = [0.0f64; 36];

        unsafe {
            // Arena init null / too-small / misaligned
            assert_eq!(astrosnail_arena_init(core::ptr::null_mut(), ASTROSNAIL_ARENA_TOTAL_BYTES), -1);
            assert_eq!(astrosnail_arena_init(base as *mut c_void, 64), -1);
            assert_eq!(
                astrosnail_arena_init(base.add(1) as *mut c_void, ASTROSNAIL_ARENA_TOTAL_BYTES),
                -2
            );

            // Misaligned pointers rejected
            assert_eq!(compute_spatial_mad_floor_256_c(mis_f32, core::ptr::null(), 16), 0.0);
            assert_eq!(
                beltrami_morse_transient_gate_f32(
                    mis_f32,
                    core::ptr::null(),
                    core::ptr::null(),
                    4,
                    4,
                    buf_f32.as_mut_ptr(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut()
                ),
                -1
            );
            assert_eq!(
                morse_transient_gate_step_1d_f32(
                    mis_morse,
                    1.0,
                    0.0,
                    core::ptr::null_mut(),
                    core::ptr::null_mut()
                ),
                -1
            );
            assert_eq!(
                so6_kelvin_mandel_rotor_f64(
                    mis_f64,
                    c6_64.as_ptr(),
                    m6_64.as_mut_ptr(),
                    c6_64.as_mut_ptr(),
                    core::ptr::null_mut()
                ),
                -1
            );

            // Overlapping buffers rejected (derive const/mut pointers from a single raw mut pointer for Miri Stacked Borrows)
            let buf_ptr = buf_f32.as_mut_ptr();
            let m6_ptr = m6_64.as_mut_ptr();
            assert_eq!(
                beltrami_morse_transient_gate_f32(
                    buf_ptr as *const f32,
                    core::ptr::null(),
                    core::ptr::null(),
                    4,
                    4,
                    buf_ptr,
                    core::ptr::null_mut(),
                    core::ptr::null_mut()
                ),
                -1
            );
            assert_eq!(
                ephemeris_clock_nope_split_f32(
                    buf_ptr as *const f32,
                    16,
                    0.8,
                    buf_u8.as_mut_ptr(),
                    buf_ptr
                ),
                -1
            );
            assert_eq!(
                so8_skew_triad_step_f32(
                    buf_ptr as *const f32,
                    buf_ptr as *const f32,
                    core::ptr::null(),
                    8,
                    0.1,
                    buf_ptr
                ),
                -1
            );
            assert_eq!(
                so6_kelvin_mandel_rotor_f64(
                    r3_64.as_ptr(),
                    c6_64.as_ptr(),
                    m6_ptr,
                    m6_ptr,
                    core::ptr::null_mut()
                ),
                -1
            );
            assert_eq!(
                retract_void_step0_homotopy_f32(
                    buf_ptr as *const f32,
                    core::ptr::null(),
                    16,
                    buf_ptr
                ),
                -1
            );

            // Non-finite scalar params rejected cleanly
            let mut ox = 0.0f32;
            let mut oy = 0.0f32;
            let mut oz = 0.0f32;
            assert_eq!(
                beltrami_jet_poincare_step_f32(
                    f32::NAN,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    1.0,
                    &mut ox,
                    &mut oy,
                    &mut oz
                ),
                -1
            );
            let mut out_cas = [0.0f32; 8];
            assert_eq!(
                so8_astrometry_triad_cascade_f32(
                    buf_f32.as_ptr(),
                    1,
                    buf_f32.as_ptr(),
                    f32::INFINITY,
                    out_cas.as_mut_ptr(),
                    core::ptr::null_mut()
                ),
                -1
            );
        }
    }
}
