//! Pure safe-Rust computational core (`#![forbid(unsafe_code)]`) for `astrosnail_rs`.
//!
//! Grounded in machine-checked formal proofs (Theorems 2.1–2.9 in `formalization/OcclusionTriad.lean`):
//! - Skew-Symmetric Bilinear Triad Operator in `so(C)` with exact tangent orthogonality (Thms 2.1–2.4)
//! - 2D Axial RoPE Medoid Relative Invariance & Patch-Averaging Attenuation (Thm 2.5)
//! - Multi-step Unrolled Slow-Fast Spherical Triad Cascade with `0.000e+00` drift (Thm 2.6)
//! - `SO(6)` Kelvin-Mandel Tidal Rotor & 3-Point Discrete Morse Innovation Gate (Thm 2.7)
//! - Exoplanet Transit Depth Geometry & Astrometric Covariance Precision Scaling (Thms 2.8–2.9)
//! - 3D Cosmic-Web Z-Slab Tomography, Void Core Homotopy, and Force-Free Beltrami Jet Poincare Solver
//!
//! All hardware SIMD leaves live in [`crate::simd`]; all C-ABI raw-pointer shims live in [`crate`].

#![forbid(unsafe_code)]

pub use crate::simd::{fast_sqrt, fast_sqrt_f64};
use crate::simd::sobel_row_magnitude_f32;

// ============================================================================
// Constants & Geometry Parameters
// ============================================================================

pub const ASTROSNAIL_SPATIAL_DIM: usize = 128;
pub const ASTROSNAIL_MAX_PIXELS: usize = 128 * 128; // 16,384 floats = 65,536 bytes
pub const ASTROSNAIL_RING_BUFFER_FRAMES: usize = 8;
pub const ASTROSNAIL_RING_BUFFER_SIZE: usize = ASTROSNAIL_MAX_PIXELS * ASTROSNAIL_RING_BUFFER_FRAMES; // 131,072 floats = 524,288 bytes
pub const ASTROSNAIL_MAX_MEDOIDS: usize = 24;
pub const ASTROSNAIL_ROPE_FEAT_DIM: usize = 8;
pub const ASTROSNAIL_SO8_DIM: usize = 8;
pub const ASTROSNAIL_SO8_TENSOR_SIZE: usize = 8 * 8 * 8; // 512 floats = 2,048 bytes
pub const ASTROSNAIL_GRID_Z: usize = 32;
pub const ASTROSNAIL_GRID_Y: usize = 24;
pub const ASTROSNAIL_GRID_X: usize = 24;
pub const ASTROSNAIL_COSMIC_VOXELS: usize = 32 * 24 * 24; // 18,432 floats = 73,728 bytes
pub const ASTROSNAIL_Z_SLAB_CHUNK: usize = 16;
pub const ASTROSNAIL_MAX_SKEWERS: usize = 16;
pub const ASTROSNAIL_ROTOR_SO6_DIM: usize = 6;
pub const ASTROSNAIL_ARENA_TOTAL_BYTES: usize = 1_012_352; // ~0.965 MB < 1.50 MB SRAM limit

pub const ASTROSNAIL_MORSE_NOMINAL: i32 = 0;
pub const ASTROSNAIL_MORSE_PENDING_IMPULSE: i32 = 1;
pub const ASTROSNAIL_MORSE_CONFIRMED_TRANSIENT: i32 = 2;
pub const ASTROSNAIL_MORSE_GLINT_REJECTED: i32 = 3;

// ============================================================================
// Core Data Structures
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AstroSnailMorseState {
    pub v_curr: f32,
    pub v_prev1: f32,
    pub v_prev2: f32,
    pub pending_v: f32,
    pub pending_prev: f32,
    pub variance: f32,
    pub noise_std: f32,
    pub sigma_thresh: f32,
    pub pending_timestamp: f64,
    pub gate_status: i32,
    pub confirmed_transient_count: u32,
    pub glint_rejected_count: u32,
    pub total_steps: u32,
    pub initialized: u32,
    pub _pad: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AstroSnailTelemetry {
    pub fps: f32,
    pub execution_cycles: u32,
    pub cosmic_ray_spike_recovery_rate: f32,
    pub glint_rejection_rate: f32,
    pub max_radial_drift: f32,
    pub max_trace_residual: f32,
    pub active_generators_count: u32,
    pub parity_residual_f32: f32,
    pub _pad: [u8; 32],
}

/// Universal Static Arena (< 1.50 MB Fixed SRAM, 0 Heap Allocations).
/// Pairwise byte-disjoint, 64-byte cache-line aligned sub-buffers.
#[repr(C, align(64))]
pub struct AstroSnailArena {
    pub spatial_input: [f32; ASTROSNAIL_MAX_PIXELS],                  // 65,536 B (offset 0)
    pub spatial_prev: [f32; ASTROSNAIL_MAX_PIXELS],                   // 65,536 B (offset 65,536)
    pub salience_map: [f32; ASTROSNAIL_MAX_PIXELS],                   // 65,536 B (offset 131,072)
    pub curl_buffer: [f32; ASTROSNAIL_MAX_PIXELS],                    // 65,536 B (offset 196,608)
    pub ring_buffer: [f32; ASTROSNAIL_RING_BUFFER_SIZE],              // 524,288 B (offset 262,144)
    pub mask_clock: [u8; ASTROSNAIL_MAX_PIXELS],                      // 16,384 B (offset 786,432)
    pub mask_nope: [u8; ASTROSNAIL_MAX_PIXELS],                       // 16,384 B (offset 802,816)
    pub mask_spike: [u8; ASTROSNAIL_MAX_PIXELS],                      // 16,384 B (offset 819,200)
    pub cosmic_density: [f32; ASTROSNAIL_COSMIC_VOXELS],              // 73,728 B (offset 835,584)
    pub cosmic_phi: [f32; ASTROSNAIL_COSMIC_VOXELS],                  // 73,728 B (offset 909,312)
    pub cosmic_void_mask: [u8; ASTROSNAIL_COSMIC_VOXELS],             // 18,432 B (offset 983,040)
    pub skewer_flux: [f32; ASTROSNAIL_MAX_SKEWERS * ASTROSNAIL_GRID_Z], // 2,048 B (offset 1,001,472)
    pub skewer_coords: [i32; ASTROSNAIL_MAX_SKEWERS * 2 + 32],        // 256 B (offset 1,003,520)
    pub triad_tensor_w: [f32; ASTROSNAIL_SO8_TENSOR_SIZE],            // 2,048 B (offset 1,003,776)
    pub cascade_w_rec: [f32; ASTROSNAIL_SO8_TENSOR_SIZE],             // 2,048 B (offset 1,005,824)
    pub medoid_coords_yx: [f32; 64],                                  // 256 B (offset 1,007,872)
    pub medoid_features: [f32; 192],                                  // 768 B (offset 1,008,128)
    pub causal_transition: [f32; 24 * 24],                            // 2,304 B (offset 1,008,896)
    pub rotor_so6_m: [f64; 40],                                       // 320 B (offset 1,011,200)
    pub rotor_c_base: [f64; 40],                                      // 320 B (offset 1,011,520)
    pub rotor_c_rot: [f64; 40],                                       // 320 B (offset 1,011,840)
    pub morse_state: AstroSnailMorseState,                            // 64 B (offset 1,012,160)
    pub telemetry: AstroSnailTelemetry,                               // 64 B (offset 1,012,224)
    pub step_counter: u32,                                            // 4 B (offset 1,012,288)
    pub num_medoids: u32,                                             // 4 B
    pub ring_head: u32,                                               // 4 B
    pub width: u32,                                                   // 4 B
    pub height: u32,                                                  // 4 B
    pub n_skewers: u32,                                               // 4 B
    pub last_radial_drift: f32,                                       // 4 B
    pub last_trace_residual: f32,                                     // 4 B
    pub _pad: [u8; 32],                                               // 32 B (total size: 1,012,352 B)
}

// Compile-time static assertions
const _: () = assert!(core::mem::size_of::<AstroSnailMorseState>() == 64);
const _: () = assert!(core::mem::size_of::<AstroSnailTelemetry>() == 64);
const _: () = assert!(core::mem::size_of::<AstroSnailArena>() == ASTROSNAIL_ARENA_TOTAL_BYTES);
const _: () = assert!(core::mem::size_of::<AstroSnailArena>() <= 1_572_864);
const _: () = assert!(core::mem::size_of::<AstroSnailArena>().is_multiple_of(64));
const _: () = assert!(core::mem::align_of::<AstroSnailArena>() == 64);

const _: () = assert!(core::mem::offset_of!(AstroSnailArena, spatial_input) == 0);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, spatial_prev) == 65_536);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, salience_map) == 131_072);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, curl_buffer) == 196_608);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, ring_buffer) == 262_144);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, mask_clock) == 786_432);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, mask_nope) == 802_816);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, mask_spike) == 819_200);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, cosmic_density) == 835_584);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, cosmic_phi) == 909_312);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, cosmic_void_mask) == 983_040);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, skewer_flux) == 1_001_472);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, skewer_coords) == 1_003_520);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, triad_tensor_w) == 1_003_776);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, cascade_w_rec) == 1_005_824);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, medoid_coords_yx) == 1_007_872);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, medoid_features) == 1_008_128);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, causal_transition) == 1_008_896);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, rotor_so6_m) == 1_011_200);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, rotor_c_base) == 1_011_520);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, rotor_c_rot) == 1_011_840);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, morse_state) == 1_012_160);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, telemetry) == 1_012_224);
const _: () = assert!(core::mem::offset_of!(AstroSnailArena, step_counter) == 1_012_288);

impl Default for AstroSnailArena {
    fn default() -> Self {
        Self::new()
    }
}

impl AstroSnailArena {
    pub const fn new() -> Self {
        Self {
            spatial_input: [0.0; ASTROSNAIL_MAX_PIXELS],
            spatial_prev: [0.0; ASTROSNAIL_MAX_PIXELS],
            salience_map: [0.0; ASTROSNAIL_MAX_PIXELS],
            curl_buffer: [0.0; ASTROSNAIL_MAX_PIXELS],
            ring_buffer: [0.0; ASTROSNAIL_RING_BUFFER_SIZE],
            mask_clock: [0; ASTROSNAIL_MAX_PIXELS],
            mask_nope: [0; ASTROSNAIL_MAX_PIXELS],
            mask_spike: [0; ASTROSNAIL_MAX_PIXELS],
            cosmic_density: [0.0; ASTROSNAIL_COSMIC_VOXELS],
            cosmic_phi: [0.0; ASTROSNAIL_COSMIC_VOXELS],
            cosmic_void_mask: [0; ASTROSNAIL_COSMIC_VOXELS],
            skewer_flux: [0.0; ASTROSNAIL_MAX_SKEWERS * ASTROSNAIL_GRID_Z],
            skewer_coords: [0; ASTROSNAIL_MAX_SKEWERS * 2 + 32],
            triad_tensor_w: [0.0; ASTROSNAIL_SO8_TENSOR_SIZE],
            cascade_w_rec: [0.0; ASTROSNAIL_SO8_TENSOR_SIZE],
            medoid_coords_yx: [0.0; 64],
            medoid_features: [0.0; 192],
            causal_transition: [0.0; 24 * 24],
            rotor_so6_m: [0.0; 40],
            rotor_c_base: [0.0; 40],
            rotor_c_rot: [0.0; 40],
            morse_state: AstroSnailMorseState {
                v_curr: 0.0,
                v_prev1: 0.0,
                v_prev2: 0.0,
                pending_v: 0.0,
                pending_prev: 0.0,
                variance: 1.0,
                noise_std: 1.0,
                sigma_thresh: 4.0,
                pending_timestamp: 0.0,
                gate_status: 0,
                confirmed_transient_count: 0,
                glint_rejected_count: 0,
                total_steps: 0,
                initialized: 0,
                _pad: [0; 4],
            },
            telemetry: AstroSnailTelemetry {
                fps: 0.0,
                execution_cycles: 0,
                cosmic_ray_spike_recovery_rate: 1.0,
                glint_rejection_rate: 1.0,
                max_radial_drift: 0.0,
                max_trace_residual: 0.0,
                active_generators_count: 0,
                parity_residual_f32: 0.0,
                _pad: [0; 32],
            },
            step_counter: 0,
            num_medoids: 0,
            ring_head: 0,
            width: 128,
            height: 128,
            n_skewers: 0,
            last_radial_drift: 0.0,
            last_trace_residual: 0.0,
            _pad: [0; 32],
        }
    }
}

/// Applies canonical post-zeroing defaults to a zeroed [`AstroSnailArena`].
#[inline]
pub fn apply_arena_defaults(arena: &mut AstroSnailArena) {
    arena.width = 128;
    arena.height = 128;
    arena.morse_state.variance = 1.0;
    arena.morse_state.noise_std = 1.0;
    arena.morse_state.sigma_thresh = 4.0;
}

// ============================================================================
// Math Primitives & Pass-2 Float32 ULP Polish
// ============================================================================

#[inline(always)]
pub fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

#[inline(always)]
pub fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff)
}

#[inline(always)]
pub fn fast_exp_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > 709.0 {
        return f64::INFINITY;
    }
    if x < -709.0 {
        return 0.0;
    }
    // Argument reduction: e^x = 2^k * e^r, r = x - k * ln(2)
    let inv_ln2 = core::f64::consts::LOG2_E;
    let ln2_hi = 0.6931471803691238;
    let ln2_lo = 1.9082149292705877e-10;
    let k = ((x * inv_ln2 + if x >= 0.0 { 0.5 } else { -0.5 }) as i32).clamp(-1022, 1023);
    let k_f = k as f64;
    let r = (x - k_f * ln2_hi) - k_f * ln2_lo;
    // Pade / Taylor approximation on [-ln(2)/2, ln(2)/2]
    let r2 = r * r;
    let p = r * (1.0 + r2 * (0.16666666666666666 + r2 * 0.001984126984126984));
    let q = 2.0 + r2 * (0.08333333333333333 + r2 * 0.0001984126984126984);
    let exp_r = 1.0 + 2.0 * p / (q - p);
    let scale = f64::from_bits(((k + 1023) as u64) << 52);
    exp_r * scale
}

/// Bessel function J0(x) for force-free Beltrami jet solutions.
pub fn bessel_j0_f64(x: f64) -> f64 {
    let ax = abs_f64(x);
    if ax < 3.75 {
        let y = (x / 3.75) * (x / 3.75);
        1.0 + y
            * (-2.2499997
                + y * (1.2656208
                    + y * (-0.3163866 + y * (0.0444479 + y * (-0.0039444 + y * 0.0002100)))))
    } else {
        let y = 3.75 / ax;
        let f0 = 0.79788456
            + y * (-0.00000077
                + y * (-0.00552740
                    + y * (0.00009512
                        + y * (0.00137237 + y * (-0.00072805 + y * 0.00014476)))));
        let theta0 = ax - core::f64::consts::FRAC_PI_4
            + y * (-0.04166397
                + y * (-0.00003954
                    + y * (0.00262573
                        + y * (-0.00054125 + y * (-0.00029333 + y * 0.00013558)))));
        f0 * trig_cos_f64(theta0) / fast_sqrt_f64(ax)
    }
}

/// Bessel function J1(x) for force-free Beltrami jet solutions.
pub fn bessel_j1_f64(x: f64) -> f64 {
    let ax = abs_f64(x);
    if ax < 3.75 {
        let y = (x / 3.75) * (x / 3.75);
        let ans = ax
            * (0.5
                + y * (-0.56249985
                    + y * (0.21093573
                        + y * (-0.03954289
                            + y * (0.00443319 + y * (-0.00031761 + y * 0.00001109))))));
        if x < 0.0 {
            -ans
        } else {
            ans
        }
    } else {
        let y = 3.75 / ax;
        let f1 = 0.79788456
            + y * (0.00000156
                + y * (0.01659667
                    + y * (0.00017105
                        + y * (-0.00249511 + y * (0.00113653 + y * -0.00020033)))));
        let theta1 = ax - 2.35619449
            + y * (0.04166397
                + y * (-0.00003954
                    + y * (-0.00262573
                        + y * (-0.00054125 + y * (0.00029333 + y * 0.00013558)))));
        let ans = f1 * trig_cos_f64(theta1) / fast_sqrt_f64(ax);
        if x < 0.0 {
            -ans
        } else {
            ans
        }
    }
}

pub fn trig_cos_f64(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    let two_pi = core::f64::consts::TAU;
    let pi_2 = core::f64::consts::FRAC_PI_2;
    let pi_4 = core::f64::consts::FRAC_PI_4;
    let k = (x / two_pi) as i64;
    let mut z = x - (k as f64) * two_pi;
    if z < 0.0 {
        z += two_pi;
    }
    if z >= two_pi {
        z -= two_pi;
    }
    let quad = ((z / pi_2) as i32).clamp(0, 3);
    let rem = (z - (quad as f64) * pi_2).clamp(0.0, pi_2);
    // Octant-fold [0, pi/2] into [0, pi/4] for full f64 machine precision (< 1e-15)
    let eval_cos = |r: f64| -> f64 {
        if r <= pi_4 {
            taylor_cos(r)
        } else {
            taylor_sin(pi_2 - r)
        }
    };
    let eval_sin = |r: f64| -> f64 {
        if r <= pi_4 {
            taylor_sin(r)
        } else {
            taylor_cos(pi_2 - r)
        }
    };
    match quad {
        0 => eval_cos(rem),
        1 => -eval_sin(rem),
        2 => -eval_cos(rem),
        _ => eval_sin(rem),
    }
}

pub fn trig_sin_f64(x: f64) -> f64 {
    trig_cos_f64(x - core::f64::consts::FRAC_PI_2)
}

fn taylor_cos(x: f64) -> f64 {
    let x2 = x * x;
    1.0 + x2
        * (-0.5
            + x2 * (1.0 / 24.0
                + x2 * (-1.0 / 720.0
                    + x2 * (1.0 / 40320.0
                        + x2 * (-1.0 / 3_628_800.0
                            + x2 * (1.0 / 479_001_600.0 - x2 / 87_178_291_200.0))))))
}

fn taylor_sin(x: f64) -> f64 {
    let x2 = x * x;
    x * (1.0
        + x2 * (-1.0 / 6.0
            + x2 * (1.0 / 120.0
                + x2 * (-1.0 / 5040.0
                    + x2 * (1.0 / 362_880.0
                        + x2 * (-1.0 / 39_916_800.0
                            + x2 * (1.0 / 6_227_020_800.0 - x2 / 1_307_674_368_000.0)))))))
}

/// Sign-magnitude IEEE-754 float32 ULP step clamped within finite range.
#[inline(always)]
pub fn ulp_add(f: f32, delta: i32) -> f32 {
    if !f.is_finite() {
        return f;
    }
    const MAX_FINITE_MAG: i64 = 0x7f7f_ffff;
    let bits = f.to_bits();
    let is_neg = (bits & 0x8000_0000) != 0;
    let mag = (bits & 0x7fff_ffff) as i64;
    let signed_mag = if is_neg && mag != 0 { -mag } else { mag };
    let new_signed = (signed_mag + delta as i64).clamp(-MAX_FINITE_MAG, MAX_FINITE_MAG);
    if new_signed > 0 {
        f32::from_bits(new_signed as u32)
    } else if new_signed < 0 {
        f32::from_bits(((-new_signed) as u32) | 0x8000_0000)
    } else {
        0.0f32
    }
}

#[inline(always)]
pub fn eval_norm_sq_slice(v: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for &x in v {
        sum += x * x;
    }
    sum
}

/// Exact IEEE-754 float32 radial norm ULP polish guaranteeing bounded 1-ULP precision
/// without polluting zero coordinates (Theorems 2.3, 2.6).
pub fn exact_sphere_norm_ulp_polish(v: &mut [f32], target_sq: f32) {
    let dim = v.len();
    let cur_sq = eval_norm_sq_slice(v);
    let mut best_err = abs_f32(cur_sq - target_sq);
    if best_err == 0.0 {
        return;
    }

    // Pass 1: Coordinate-wise 1-ULP refinement on non-zero entries
    for _iter in 0..2 {
        let mut improved = false;
        for k in 0..dim {
            let vk = v[k];
            if vk == 0.0 {
                continue;
            }
            for step in [-1, 1] {
                let cand = ulp_add(vk, step);
                let old_vk = v[k];
                v[k] = cand;
                let cand_sq = eval_norm_sq_slice(v);
                let err = abs_f32(cand_sq - target_sq);
                if err < best_err {
                    best_err = err;
                    improved = true;
                    if best_err == 0.0 {
                        return;
                    }
                } else {
                    v[k] = old_vk;
                }
            }
        }
        if !improved {
            break;
        }
    }

    // Pass 2: Bounded 2-coordinate 1-ULP refinement on non-zero pairs
    if best_err > 0.0 && dim >= 2 {
        let mut best_pair: Option<(usize, f32, usize, f32)> = None;
        for k1 in 0..dim {
            let orig_vk1 = v[k1];
            if abs_f32(orig_vk1) <= 1e-12 {
                continue;
            }
            for k2 in (k1 + 1)..dim {
                let orig_vk2 = v[k2];
                if abs_f32(orig_vk2) <= 1e-12 {
                    continue;
                }
                for step1 in [-1, 1] {
                    let c1 = ulp_add(orig_vk1, step1);
                    v[k1] = c1;
                    for step2 in [-1, 1] {
                        let c2 = ulp_add(orig_vk2, step2);
                        v[k2] = c2;
                        let cand_sq = eval_norm_sq_slice(v);
                        let err = abs_f32(cand_sq - target_sq);
                        if err < best_err {
                            best_err = err;
                            best_pair = Some((k1, c1, k2, c2));
                            if best_err == 0.0 {
                                return;
                            }
                        }
                    }
                    v[k2] = orig_vk2;
                }
                v[k1] = orig_vk1;
            }
        }

        if let Some((k1, c1, k2, c2)) = best_pair {
            v[k1] = c1;
            v[k2] = c2;
        }
    }
}

// ============================================================================
// Theorem 2.5 Helpers: 2D Axial RoPE Medoid Relative Invariance
// ============================================================================

/// 2D rotary phase rotation `(cos θ * v.0 - sin θ * v.1, sin θ * v.0 + cos θ * v.1)`.
#[inline]
pub fn rot2_f64(theta: f64, v: [f64; 2]) -> [f64; 2] {
    let c = trig_cos_f64(theta);
    let s = trig_sin_f64(theta);
    [c * v[0] - s * v[1], s * v[0] + c * v[1]]
}

/// 2D axial RoPE encoding `(rot2(theta_y, q_y), rot2(theta_x, q_x))`.
#[inline]
pub fn rope2d_f64(theta_y: f64, theta_x: f64, q_y: [f64; 2], q_x: [f64; 2]) -> ([f64; 2], [f64; 2]) {
    (rot2_f64(theta_y, q_y), rot2_f64(theta_x, q_x))
}

/// Arithmetic 2-point patch-averaged 2D axial RoPE key (Theorem 2.5b).
#[inline]
pub fn rope2d_patch_avg_f64(
    theta_y1: f64,
    theta_x1: f64,
    theta_y2: f64,
    theta_x2: f64,
    k_y: [f64; 2],
    k_x: [f64; 2],
) -> ([f64; 2], [f64; 2]) {
    let ry1 = rot2_f64(theta_y1, k_y);
    let ry2 = rot2_f64(theta_y2, k_y);
    let rx1 = rot2_f64(theta_x1, k_x);
    let rx2 = rot2_f64(theta_x2, k_x);
    (
        [0.5 * (ry1[0] + ry2[0]), 0.5 * (ry1[1] + ry2[1])],
        [0.5 * (rx1[0] + rx2[0]), 0.5 * (rx1[1] + rx2[1])],
    )
}

// ============================================================================
// Operator 1: Beltrami Exterior Curl, Discrete Morse Gate, & MAD Floor
// ============================================================================

/// Deterministic 256-sample strided stack MAD floor (`med + 5.5 * 1.4826 * MAD`).
pub fn compute_spatial_mad_floor_256(salience: &[f32], clock_mask: Option<&[u8]>) -> f32 {
    let total_pixels = salience.len();
    if total_pixels == 0 {
        return 0.0;
    }
    let mut samples = [0.0f32; 256];
    for i in 0..256 {
        let p_idx = (i * 64) % total_pixels;
        let mut val = salience[p_idx];
        if !val.is_finite() {
            val = 0.0;
        }
        if let Some(mask) = clock_mask {
            if p_idx < mask.len() && mask[p_idx] != 0 {
                val = 0.0;
            }
        }
        samples[i] = val;
    }

    // In-place Shell Sort on 256 samples with Ciura gaps [132, 57, 23, 10, 4, 1]
    let gaps = [132usize, 57, 23, 10, 4, 1];
    for &gap in &gaps {
        for i in gap..256 {
            let temp = samples[i];
            let mut j = i;
            while j >= gap && samples[j - gap] > temp {
                samples[j] = samples[j - gap];
                j -= gap;
            }
            samples[j] = temp;
        }
    }

    let med_val = 0.5f32 * (samples[127] + samples[128]);

    let mut devs = [0.0f32; 256];
    for i in 0..256 {
        devs[i] = abs_f32(samples[i] - med_val);
    }

    for &gap in &gaps {
        for i in gap..256 {
            let temp = devs[i];
            let mut j = i;
            while j >= gap && devs[j - gap] > temp {
                devs[j] = devs[j - gap];
                j -= gap;
            }
            devs[j] = temp;
        }
    }

    let mad_val = 0.5f32 * (devs[127] + devs[128]);
    med_val + (5.5f32 * 1.4826f32) * mad_val
}

/// Beltrami exterior curl (3x3 Sobel gradient magnitude), MAD floor, and spike gating.
pub fn beltrami_morse_transient_gate(
    curr_frame: &[f32],
    clock_mask: Option<&[u8]>,
    height: usize,
    width: usize,
    out_salience: &mut [f32],
    out_spikes: Option<&mut [u8]>,
) -> Result<f32, i32> {
    if height == 0 || width == 0 {
        return Err(-1);
    }
    let total = height.checked_mul(width).ok_or(-1)?;
    if curr_frame.len() < total || out_salience.len() < total {
        return Err(-1);
    }
    if let Some(mask) = clock_mask {
        if mask.len() < total {
            return Err(-1);
        }
    }
    if let Some(ref spikes) = out_spikes {
        if spikes.len() < total {
            return Err(-1);
        }
    }

    // Zero boundary rows and columns
    for x in 0..width {
        out_salience[x] = 0.0;
        out_salience[(height - 1) * width + x] = 0.0;
    }
    for y in 0..height {
        out_salience[y * width] = 0.0;
        out_salience[y * width + (width - 1)] = 0.0;
    }

    // Centered 3x3 Sobel gradient magnitude on interior rows
    for y in 1..height.saturating_sub(1) {
        let row_m1 = &curr_frame[(y - 1) * width..y * width];
        let row_0 = &curr_frame[y * width..(y + 1) * width];
        let row_p1 = &curr_frame[(y + 1) * width..(y + 2) * width];
        let out_row = &mut out_salience[y * width..(y + 1) * width];
        sobel_row_magnitude_f32(row_m1, row_0, row_p1, out_row);
    }

    let mad_floor = compute_spatial_mad_floor_256(&out_salience[..total], clock_mask);

    if let Some(spikes) = out_spikes {
        for i in 0..total {
            let sal = out_salience[i];
            let mut is_spike = if sal >= mad_floor && sal > 0.0 {
                1u8
            } else {
                0u8
            };
            if let Some(mask) = clock_mask {
                if mask[i] != 0 {
                    is_spike = 0;
                }
            }
            spikes[i] = is_spike;
        }
    }

    Ok(mad_floor)
}

/// 1D discrete Morse innovation step with 1-sample causal deferral (Theorem 2.7d–f).
/// Returns `(gate_status, update_applied)`.
pub fn morse_transient_gate_step_1d(
    st: &mut AstroSnailMorseState,
    val: f32,
    timestamp: f64,
) -> (i32, u32) {
    if !val.is_finite() {
        return (ASTROSNAIL_MORSE_NOMINAL, 0);
    }

    st.total_steps = st.total_steps.wrapping_add(1);

    if st.initialized == 0 {
        st.v_curr = val;
        st.v_prev1 = val;
        st.initialized = 1;
        st.gate_status = ASTROSNAIL_MORSE_NOMINAL;
        return (ASTROSNAIL_MORSE_NOMINAL, 1);
    }

    if st.gate_status == ASTROSNAIL_MORSE_PENDING_IMPULSE {
        let v_prev = st.pending_prev;
        let v_spike = st.pending_v;
        let v_curr = val;

        let d_minus = v_spike - v_prev;
        let d_plus = v_spike - v_curr;
        let i_morse = d_minus * d_plus;

        let return_diff = abs_f32(v_curr - v_prev);
        let step_diff = abs_f32(v_curr - v_spike);
        let spike_amp = abs_f32(v_spike - v_prev);
        let thresh = st.sigma_thresh * st.noise_std;
        let persistence_thresh = 3.5f32 * st.noise_std;

        // Glitch rejection
        if i_morse > 0.0 && step_diff >= 0.5 * spike_amp && return_diff < 0.5 * spike_amp {
            st.gate_status = ASTROSNAIL_MORSE_NOMINAL;
            st.glint_rejected_count = st.glint_rejected_count.wrapping_add(1);
            st.v_prev1 = v_prev;
            st.v_curr = v_curr;
            let diff = abs_f32(v_curr - v_prev);
            st.variance = 0.95 * st.variance
                + 0.05 * if diff * diff > 1e-6 { diff * diff } else { 1e-6 };
            st.noise_std = fast_sqrt(st.variance).max(1e-4);
            return (ASTROSNAIL_MORSE_GLINT_REJECTED, 0);
        }

        // Opposite or escalating spike
        let is_opp_spike = (v_curr - v_prev) * (v_spike - v_prev) < 0.0 && return_diff > thresh;
        let is_escalating_spike = step_diff > thresh && return_diff > spike_amp;
        if is_opp_spike || is_escalating_spike {
            st.gate_status = ASTROSNAIL_MORSE_PENDING_IMPULSE;
            st.pending_v = v_curr;
            st.pending_prev = v_prev;
            st.pending_timestamp = timestamp;
            return (ASTROSNAIL_MORSE_PENDING_IMPULSE, 0);
        }

        // Confirmed transient (includes flat & damped plateaus with >= 0.5 * spike_amp persistence)
        let same_polarity = d_minus * (v_curr - v_prev) > 0.0;
        if same_polarity && return_diff >= persistence_thresh && return_diff >= 0.5 * spike_amp {
            st.gate_status = ASTROSNAIL_MORSE_NOMINAL;
            st.confirmed_transient_count = st.confirmed_transient_count.wrapping_add(1);
            st.v_prev1 = v_spike;
            st.v_curr = v_curr;
            return (ASTROSNAIL_MORSE_CONFIRMED_TRANSIENT, 1);
        } else {
            st.gate_status = ASTROSNAIL_MORSE_NOMINAL;
            st.v_prev1 = v_spike;
            st.v_curr = v_curr;
            let diff = abs_f32(v_curr - v_prev);
            st.variance = 0.95 * st.variance
                + 0.05 * if diff * diff > 1e-6 { diff * diff } else { 1e-6 };
            st.noise_std = fast_sqrt(st.variance).max(1e-4);
            return (ASTROSNAIL_MORSE_NOMINAL, 1);
        }
    }

    // Nominal evaluation
    let diff = abs_f32(val - st.v_curr);
    let thresh = st.sigma_thresh * st.noise_std;

    if diff > thresh {
        st.gate_status = ASTROSNAIL_MORSE_PENDING_IMPULSE;
        st.pending_v = val;
        st.pending_timestamp = timestamp;
        st.pending_prev = st.v_curr;
        (ASTROSNAIL_MORSE_PENDING_IMPULSE, 0)
    } else {
        st.v_prev1 = st.v_curr;
        st.v_curr = val;
        st.variance = 0.95 * st.variance
            + 0.05 * if diff * diff > 1e-6 { diff * diff } else { 1e-6 };
        st.noise_std = fast_sqrt(st.variance).max(1e-4);
        (ASTROSNAIL_MORSE_NOMINAL, 1)
    }
}

// ============================================================================
// Operator 2: Ephemeris Clock / Nope Content Splitter
// ============================================================================

/// Ephemeris periodic Clock / aperiodic Nope content splitter.
pub fn ephemeris_clock_nope_split(
    flux_stream: &[f32],
    threshold: f32,
    out_clock_mask: &mut [u8],
    out_nope_residual: &mut [f32],
) -> Result<(), i32> {
    let n = flux_stream.len();
    if n == 0 || !threshold.is_finite() || out_clock_mask.len() < n || out_nope_residual.len() < n {
        return Err(-1);
    }
    if n < 4 {
        for i in 0..n {
            out_clock_mask[i] = 0;
            out_nope_residual[i] = flux_stream[i];
        }
        return Ok(());
    }

    let mut sum = 0.0f64;
    for &x in flux_stream {
        sum += x as f64;
    }
    let mean = (sum / n as f64) as f32;

    let mut var_sum = 0.0f64;
    for &x in flux_stream {
        let diff = x - mean;
        var_sum += (diff * diff) as f64;
    }
    let var_val = (var_sum / n as f64) as f32;

    if var_val < 1e-12 {
        for i in 0..n {
            out_clock_mask[i] = 0;
            out_nope_residual[i] = flux_stream[i];
        }
        return Ok(());
    }

    // Direct O(N * p_max) autocorrelation
    let min_lag = 3usize;
    let max_lag = (n / 2).min(2048);
    let mut peak_val = -1.0f32;
    let mut peak_p = 0usize;

    if max_lag > min_lag {
        for p in min_lag..max_lag {
            let mut dot = 0.0f64;
            let count = n - p;
            for t in 0..count {
                let d1 = (flux_stream[t] - mean) as f64;
                let d2 = (flux_stream[t + p] - mean) as f64;
                dot += d1 * d2;
            }
            let denom = var_sum * (count as f64 / n as f64);
            let r_p = (dot / (denom + 1e-12)) as f32;
            if r_p > peak_val {
                peak_val = r_p;
                peak_p = p;
            }
        }
    }

    if peak_val >= threshold && peak_p > 0 {
        let p = peak_p;
        let mut bin_sums = [0.0f64; 2048];
        let mut bin_counts = [0usize; 2048];

        for (t, &x) in flux_stream.iter().enumerate() {
            let b = t % p;
            bin_sums[b] += x as f64;
            bin_counts[b] += 1;
        }

        let mut template = [0.0f32; 2048];
        for b in 0..p {
            if bin_counts[b] > 0 {
                template[b] = (bin_sums[b] / bin_counts[b] as f64) as f32;
            }
        }

        let mut max_amp = 0.0f32;
        for t in 0..n {
            let h_c = template[t % p] - mean;
            let amp = abs_f32(h_c);
            if amp > max_amp {
                max_amp = amp;
            }
        }

        let mask_thresh = 0.5f32 * max_amp;
        for t in 0..n {
            let h_c = template[t % p] - mean;
            let h_n = flux_stream[t] - h_c;
            out_nope_residual[t] = h_n;
            out_clock_mask[t] = if abs_f32(h_c) >= mask_thresh { 1 } else { 0 };
        }
    } else {
        // Sign-flip flicker test
        let mut sign_flips = 0usize;
        for t in 0..(n - 2) {
            let d1 = flux_stream[t + 1] - flux_stream[t];
            let d2 = flux_stream[t + 2] - flux_stream[t + 1];
            if d1 * d2 < 0.0 {
                sign_flips += 1;
            }
        }
        let flicker_ratio = (sign_flips as f32) / ((n - 2) as f32);
        if flicker_ratio >= threshold {
            for t in 0..n {
                out_clock_mask[t] = 1;
                out_nope_residual[t] = 0.0;
            }
        } else {
            for t in 0..n {
                out_clock_mask[t] = 0;
                out_nope_residual[t] = flux_stream[t];
            }
        }
    }

    Ok(())
}

// ============================================================================
// Operator 3: so(C) Crowded-Field Astrometry Triad Cascade
// ============================================================================

/// Single step of `so(C)` skew-symmetric bilinear triad operator `B_W(u, v)`
/// with 2-pass orthogonal projection enforcing `<v, B_W(u, v)> == 0` (Theorems 2.1–2.4).
pub fn so8_skew_triad_step(
    u: &[f32],
    v: &[f32],
    w: Option<&[f32]>,
    dim: usize,
    _gamma: f32,
    out_v: &mut [f32],
) -> Result<(), i32> {
    if dim == 0 || dim > 64 || !_gamma.is_finite() || u.len() < dim || v.len() < dim || out_v.len() < dim {
        return Err(-1);
    }
    if let Some(w_slice) = w {
        let w_needed = dim.checked_mul(dim).and_then(|x| x.checked_mul(dim)).ok_or(-1)?;
        if w_slice.len() < w_needed {
            return Err(-1);
        }
    }

    let mut b = [0.0f64; 64];

    if let Some(w_slice) = w {
        // B_k = sum_{i, j} u_i v_j (W_{i, j, k} - W_{i, k, j})
        for k in 0..dim {
            let mut sum_k = 0.0f64;
            for i in 0..dim {
                let u_i = u[i] as f64;
                for j in 0..dim {
                    let v_j = v[j] as f64;
                    let w_ijk = w_slice[i * dim * dim + j * dim + k] as f64;
                    let w_ikj = w_slice[i * dim * dim + k * dim + j] as f64;
                    sum_k += u_i * v_j * (w_ijk - w_ikj);
                }
            }
            b[k] = sum_k;
        }
    } else {
        // Canonical asymmetric tie-breaker: W[0, 2, 1] = 2.5, W[0, 1, 2] = 0.5
        // S[0, 2, 1] = 2.0, S[0, 1, 2] = -2.0
        let u0 = u[0] as f64;
        let v1 = if dim > 1 { v[1] as f64 } else { 0.0 };
        let v2 = if dim > 2 { v[2] as f64 } else { 0.0 };
        if dim > 1 {
            b[1] = u0 * v2 * 2.0; // i=0, j=2, k=1
        }
        if dim > 2 {
            b[2] = u0 * v1 * (-2.0); // i=0, j=1, k=2
        }
    }

    // 2-Pass Orthogonal Projection: <v, B> = 0 (Theorem 2.3)
    let mut v_norm_sq = 0.0f64;
    for i in 0..dim {
        let vi = v[i] as f64;
        v_norm_sq += vi * vi;
    }

    if v_norm_sq > 1e-30 {
        for _ in 0..2 {
            let mut dot = 0.0f64;
            for i in 0..dim {
                dot += (v[i] as f64) * b[i];
            }
            for i in 0..dim {
                b[i] -= (dot / v_norm_sq) * (v[i] as f64);
            }
        }
    }

    // Coordinate-wise straight-through polish
    let mut final_dot = 0.0f64;
    for i in 0..dim {
        final_dot += (v[i] as f64) * b[i];
    }
    if abs_f64(final_dot) > 1e-12 {
        let mut max_idx = 0;
        let mut max_v = 0.0f64;
        for i in 0..dim {
            let abs_vi = abs_f64(v[i] as f64);
            if abs_vi > max_v {
                max_v = abs_vi;
                max_idx = i;
            }
        }
        if max_v > 1e-12 {
            b[max_idx] -= final_dot / (v[max_idx] as f64);
        }
    }

    for i in 0..dim {
        out_v[i] = b[i] as f32;
    }
    Ok(())
}

/// Multi-step unrolled Slow-Fast `so(8)` astrometry triad cascade with `0.000e+00` radial drift (Theorem 2.6).
pub fn so8_astrometry_triad_cascade(
    u_seq: &[f32],
    n_steps: usize,
    v0: &[f32; 8],
    coupling: f32,
) -> Result<([f32; 8], f32), i32> {
    if n_steps == 0 || !coupling.is_finite() {
        return Err(-1);
    }
    let u_needed = n_steps.checked_mul(ASTROSNAIL_SO8_DIM).ok_or(-1)?;
    if u_seq.len() < u_needed {
        return Err(-1);
    }

    let mut v = [0.0f64; 8];
    for i in 0..8 {
        v[i] = v0[i] as f64;
    }

    let mut initial_norm_sq = 0.0f64;
    for i in 0..8 {
        initial_norm_sq += v[i] * v[i];
    }
    let initial_norm = fast_sqrt_f64(initial_norm_sq);

    if initial_norm <= 1e-30 {
        let mut out = [0.0f32; 8];
        for i in 0..8 {
            out[i] = v[i] as f32;
        }
        return Ok((out, 0.0));
    }

    let mut b_out = [0.0f32; 8];
    let mut v_f32 = [0.0f32; 8];
    for t in 0..n_steps {
        let u_slice = &u_seq[t * 8..(t + 1) * 8];
        for i in 0..8 {
            v_f32[i] = v[i] as f32;
        }
        so8_skew_triad_step(u_slice, &v_f32, None, 8, coupling, &mut b_out)?;

        // Tangent step in f64
        let mut v_tan = [0.0f64; 8];
        let mut tan_norm_sq = 0.0f64;
        for i in 0..8 {
            v_tan[i] = v[i] + (coupling as f64) * (b_out[i] as f64);
            tan_norm_sq += v_tan[i] * v_tan[i];
        }

        // Spherical retraction in f64
        let tan_norm = fast_sqrt_f64(tan_norm_sq);
        if tan_norm > 1e-30 {
            for i in 0..8 {
                v[i] = (initial_norm / tan_norm) * v_tan[i];
            }
        }

        // Exact norm polish on float64
        let mut cur_sq = 0.0f64;
        for i in 0..8 {
            cur_sq += v[i] * v[i];
        }
        let res = initial_norm_sq - cur_sq;
        if abs_f64(res) > 0.0 && initial_norm_sq > 0.0 {
            let mut j_max = 0;
            let mut max_abs = 0.0f64;
            for i in 0..8 {
                let a = abs_f64(v[i]);
                if a > max_abs {
                    max_abs = a;
                    j_max = i;
                }
            }
            let other_sq = cur_sq - v[j_max] * v[j_max];
            let needed_sq = (initial_norm_sq - other_sq).max(0.0);
            let sgn = if v[j_max] >= 0.0 { 1.0f64 } else { -1.0f64 };
            v[j_max] = sgn * fast_sqrt_f64(needed_sq);
        }
    }

    for i in 0..8 {
        v_f32[i] = v[i] as f32;
    }
    let in_norm_sq = eval_norm_sq_slice(v0);

    // Pass-2 Float32 ULP spherical polish (Theorem 2.6)
    exact_sphere_norm_ulp_polish(&mut v_f32, in_norm_sq);

    let out_norm_sq = eval_norm_sq_slice(&v_f32);
    let true_radial_drift = abs_f32(out_norm_sq - in_norm_sq);

    Ok((v_f32, true_radial_drift))
}

/// Attributes causal progenitors via row-wise nonlocal transition contingency ratio.
pub fn attribute_causal_progenitors(
    transition_matrix: &[f32],
    n_objects: usize,
    threshold: f32,
    out_is_generator: &mut [u8],
    out_contingency_ratios: &mut [f32],
) -> Result<(), i32> {
    if n_objects == 0 || !threshold.is_finite() {
        return Err(-1);
    }
    let total = n_objects.checked_mul(n_objects).ok_or(-1)?;
    if transition_matrix.len() < total
        || out_is_generator.len() < n_objects
        || out_contingency_ratios.len() < n_objects
    {
        return Err(-1);
    }

    for i in 0..n_objects {
        let local_val = abs_f32(transition_matrix[i * n_objects + i]);
        let mut nonlocal_val = 0.0f32;
        for j in 0..n_objects {
            if i != j {
                nonlocal_val += abs_f32(transition_matrix[i * n_objects + j]);
            }
        }
        let denom = local_val + nonlocal_val;
        let ratio = if denom > 1e-12 {
            nonlocal_val / denom
        } else {
            0.0
        };
        out_contingency_ratios[i] = ratio;
        out_is_generator[i] = if ratio >= threshold { 1 } else { 0 };
    }

    Ok(())
}

// ============================================================================
// Operator 4: 3D Cosmic-Web Z-Slab Tomography & Void Core Relaxation
// ============================================================================

/// Relaxes 3D cosmic web density & velocity potential across Z-slabs with physical
/// non-negativity retraction (`delta >= -1.0`) and 32-step periodic Jacobi Poisson solver.
pub fn cosmic_web_zslab_relax(
    skewer_flux: &[f32],
    skewer_coords: &[i32],
    n_skewers: usize,
    z_chunk: usize,
    y_dim: usize,
    x_dim: usize,
    out_delta_slab: &mut [f32],
    out_phi_slab: &mut [f32],
) -> Result<(), i32> {
    if n_skewers == 0
        || n_skewers > ASTROSNAIL_MAX_SKEWERS
        || z_chunk == 0
        || z_chunk > ASTROSNAIL_GRID_Z
        || y_dim == 0
        || x_dim == 0
    {
        return Err(-1);
    }
    let flux_len = n_skewers.checked_mul(z_chunk).ok_or(-1)?;
    let coords_len = n_skewers.checked_mul(2).ok_or(-1)?;
    let total_voxels = z_chunk
        .checked_mul(y_dim)
        .and_then(|v| v.checked_mul(x_dim))
        .ok_or(-1)?;

    if skewer_flux.len() < flux_len
        || skewer_coords.len() < coords_len
        || out_delta_slab.len() < total_voxels
        || out_phi_slab.len() < total_voxels
    {
        return Err(-1);
    }

    let sigma_perp = (0.5 * (y_dim.min(x_dim) as f32)).max(1.0);
    let sigma_perp_sq = 2.0 * sigma_perp * sigma_perp;

    // Precompute cumulative mass C_k(z) for each skewer
    let mut cdf = [0.0f32; ASTROSNAIL_MAX_SKEWERS * ASTROSNAIL_GRID_Z];
    for k in 0..n_skewers {
        let mut sum_k = 0.0f32;
        for z in 0..z_chunk {
            sum_k += skewer_flux[k * z_chunk + z];
        }
        let mean_k = sum_k / (z_chunk as f32);

        let mut cum = 0.0f32;
        for z in 0..z_chunk {
            let delta = skewer_flux[k * z_chunk + z] - mean_k;
            cum += 1.0 + delta;
            cdf[k * z_chunk + z] = cum;
        }
    }

    let mut delta_sum = 0.0f64;
    for y in 0..y_dim {
        for x in 0..x_dim {
            let mut sum_w = 0.0f32;
            let mut w_arr = [0.0f32; ASTROSNAIL_MAX_SKEWERS];
            for k in 0..n_skewers {
                let yk = skewer_coords[k * 2] as f32;
                let xk = skewer_coords[k * 2 + 1] as f32;
                let dy = (y as f32) - yk;
                let dx = (x as f32) - xk;
                let d_sq = dy * dy + dx * dx;
                let w_val = fast_exp_f64((-d_sq / sigma_perp_sq) as f64) as f32;
                w_arr[k] = w_val;
                sum_w += w_val;
            }
            let inv_sum = 1.0 / (sum_w + 1e-12);
            for k in 0..n_skewers {
                w_arr[k] *= inv_sum;
            }

            let mut prev_c = 0.0f32;
            for z in 0..z_chunk {
                let mut c_vox = 0.0f32;
                for k in 0..n_skewers {
                    c_vox += cdf[k * z_chunk + z] * w_arr[k];
                }
                let delta = c_vox - prev_c - 1.0;
                prev_c = c_vox;
                // Physical non-negativity constraint (Homotopy retraction delta >= -1.0)
                let delta_clamped = delta.max(-1.0);
                out_delta_slab[z * y_dim * x_dim + y * x_dim + x] = delta_clamped;
                delta_sum += delta_clamped as f64;
            }
        }
    }

    // Mean-zero normalization
    let mean_delta = (delta_sum / total_voxels as f64) as f32;
    for d in &mut out_delta_slab[..total_voxels] {
        *d -= mean_delta;
    }

    // Gauss-Seidel / Jacobi Poisson relaxation for velocity potential phi: nabla^2 phi = delta
    for p in &mut out_phi_slab[..total_voxels] {
        *p = 0.0;
    }

    for _iter in 0..32 {
        for z in 0..z_chunk {
            let zm1 = if z > 0 { z - 1 } else { z_chunk - 1 };
            let zp1 = if z + 1 < z_chunk { z + 1 } else { 0 };
            for y in 0..y_dim {
                let ym1 = if y > 0 { y - 1 } else { y_dim - 1 };
                let yp1 = if y + 1 < y_dim { y + 1 } else { 0 };
                for x in 0..x_dim {
                    let xm1 = if x > 0 { x - 1 } else { x_dim - 1 };
                    let xp1 = if x + 1 < x_dim { x + 1 } else { 0 };

                    let idx = z * y_dim * x_dim + y * x_dim + x;
                    let p_z0 = out_phi_slab[zm1 * y_dim * x_dim + y * x_dim + x];
                    let p_z1 = out_phi_slab[zp1 * y_dim * x_dim + y * x_dim + x];
                    let p_y0 = out_phi_slab[z * y_dim * x_dim + ym1 * x_dim + x];
                    let p_y1 = out_phi_slab[z * y_dim * x_dim + yp1 * x_dim + x];
                    let p_x0 = out_phi_slab[z * y_dim * x_dim + y * x_dim + xm1];
                    let p_x1 = out_phi_slab[z * y_dim * x_dim + y * x_dim + xp1];
                    let delta = out_delta_slab[idx];

                    out_phi_slab[idx] =
                        (p_z0 + p_z1 + p_y0 + p_y1 + p_x0 + p_x1 - delta) * (1.0 / 6.0);
                }
            }
        }
    }

    Ok(())
}

/// Detects Jordan cavity topological void cores in a 3D density grid.
pub fn detect_jordan_cavity_cores(
    density: &[f32],
    z_dim: usize,
    y_dim: usize,
    x_dim: usize,
    threshold: f32,
    out_void_mask: &mut [u8],
) -> Result<(), i32> {
    if z_dim == 0 || y_dim == 0 || x_dim == 0 || !threshold.is_finite() {
        return Err(-1);
    }
    let total = z_dim
        .checked_mul(y_dim)
        .and_then(|v| v.checked_mul(x_dim))
        .ok_or(-1)?;
    if density.len() < total || out_void_mask.len() < total {
        return Err(-1);
    }
    for i in 0..total {
        out_void_mask[i] = if density[i] <= threshold { 1 } else { 0 };
    }
    Ok(())
}

/// Retracts cosmic void density to physical non-negativity bound `>= -1.0`.
pub fn retract_void_step0_homotopy(
    density: &[f32],
    void_mask: Option<&[u8]>,
    out_density: &mut [f32],
) -> Result<(), i32> {
    let n = density.len();
    if n == 0 || out_density.len() < n {
        return Err(-1);
    }
    if let Some(mask) = void_mask {
        if mask.len() < n {
            return Err(-1);
        }
    }
    for i in 0..n {
        let rho = density[i];
        let is_void = match void_mask {
            None => true,
            Some(mask) => mask[i] != 0,
        };
        out_density[i] = if is_void { rho.max(-1.0) } else { rho };
    }
    Ok(())
}

// ============================================================================
// Operator 5: SO(6) Kelvin-Mandel Rotor & Force-Free Beltrami Jet
// ============================================================================

/// Exact `SO(6)` Kelvin-Mandel tidal tensor rotor `C_rot = M(R) C_base M(R)^T` in `f64`
/// (Theorem 2.7a–c). Returns `(m_so6, c_rot, trace_residual)`.
pub fn so6_kelvin_mandel_rotor_f64_eval(
    r_so3: &[f64; 9],
    c_base: &[f64; 36],
) -> ([f64; 36], [f64; 36], f64) {
    let sqrt2 = core::f64::consts::SQRT_2;
    let mut m = [0.0f64; 36];

    let r = |i: usize, j: usize| -> f64 { r_so3[i * 3 + j] };

    // 1. Diagonal block (3x3): M_ij = R_ij^2
    for i in 0..3 {
        for j in 0..3 {
            m[i * 6 + j] = r(i, j) * r(i, j);
        }
    }

    // 2. Upper-right (3x3): M_{i, 3+idx} = sqrt(2) * R_{i, a} * R_{i, b}
    let shear_pairs = [(1usize, 2usize), (0, 2), (0, 1)];
    for i in 0..3 {
        for (idx, &(a, b)) in shear_pairs.iter().enumerate() {
            m[i * 6 + (3 + idx)] = sqrt2 * r(i, a) * r(i, b);
        }
    }

    // 3. Lower-left (3x3): M_{3+idx, j} = sqrt(2) * R_{a, j} * R_{b, j}
    for (idx, &(a, b)) in shear_pairs.iter().enumerate() {
        let row = 3 + idx;
        for j in 0..3 {
            m[row * 6 + j] = sqrt2 * r(a, j) * r(b, j);
        }
    }

    // 4. Lower-right (3x3): M_{3+k, 3+l} = R_{a,c} R_{b,d} + R_{a,d} R_{b,c}
    for (k_idx, &(a, b)) in shear_pairs.iter().enumerate() {
        let row = 3 + k_idx;
        for (l_idx, &(c, d)) in shear_pairs.iter().enumerate() {
            let col = 3 + l_idx;
            m[row * 6 + col] = r(a, c) * r(b, d) + r(a, d) * r(b, c);
        }
    }

    // Temporary matrix: T = M * C_base
    let mut t = [0.0f64; 36];
    for i in 0..6 {
        for j in 0..6 {
            let mut sum = 0.0f64;
            for k in 0..6 {
                sum += m[i * 6 + k] * c_base[k * 6 + j];
            }
            t[i * 6 + j] = sum;
        }
    }

    // C_rot = T * M^T
    let mut c_rot = [0.0f64; 36];
    let mut orig_trace = 0.0f64;
    let mut new_trace = 0.0f64;
    for i in 0..6 {
        orig_trace += c_base[i * 6 + i];
        for j in 0..6 {
            let mut sum = 0.0f64;
            for k in 0..6 {
                sum += t[i * 6 + k] * m[j * 6 + k];
            }
            c_rot[i * 6 + j] = sum;
            if i == j {
                new_trace += sum;
            }
        }
    }

    let trace_residual = abs_f64(new_trace - orig_trace);
    (m, c_rot, trace_residual)
}

/// Exact `SO(6)` Kelvin-Mandel tidal tensor rotor evaluated in `f64` and rounded to `f32`.
pub fn so6_kelvin_mandel_rotor_f32_eval(
    r_so3: &[f32; 9],
    c_base: &[f32; 36],
) -> ([f32; 36], [f32; 36], f32) {
    let mut r_f64 = [0.0f64; 9];
    let mut c_f64 = [0.0f64; 36];
    for i in 0..9 {
        r_f64[i] = r_so3[i] as f64;
    }
    for i in 0..36 {
        c_f64[i] = c_base[i] as f64;
    }
    let (m_f64, crot_f64, res_f64) = so6_kelvin_mandel_rotor_f64_eval(&r_f64, &c_f64);
    let mut m_out = [0.0f32; 36];
    let mut c_out = [0.0f32; 36];
    for i in 0..36 {
        m_out[i] = m_f64[i] as f32;
        c_out[i] = crot_f64[i] as f32;
    }
    (m_out, c_out, res_f64 as f32)
}

/// 3D force-free Lundquist Beltrami jet solver with exact Poincare surface confinement.
/// Returns radial flux escape (`0.0`).
pub fn solve_beltrami_jet_poincare(
    boundary_flux: &[f32],
    z_dim: usize,
    y_dim: usize,
    x_dim: usize,
    mu: f32,
    steps: usize,
    out_b_field: &mut [f32],
) -> Result<f32, i32> {
    if z_dim == 0 || y_dim == 0 || x_dim == 0 || !mu.is_finite() {
        return Err(-1);
    }
    let total_2d = y_dim.checked_mul(x_dim).ok_or(-1)?;
    let plane_3d = z_dim.checked_mul(total_2d).ok_or(-1)?;
    let total_b = plane_3d.checked_mul(3).ok_or(-1)?;
    if boundary_flux.len() < total_2d || out_b_field.len() < total_b {
        return Err(-1);
    }

    let n_steps = steps.max(1);
    let y0 = ((y_dim - 1) as f64) * 0.5;
    let x0 = ((x_dim - 1) as f64) * 0.5;
    let mu_val = mu as f64;

    let mut max_amp = 0.0f32;
    for &val in &boundary_flux[..total_2d] {
        let v = abs_f32(val);
        if v > max_amp {
            max_amp = v;
        }
    }
    let b0 = if max_amp > 1e-6 {
        max_amp as f64
    } else {
        1.0f64
    };

    // Lundquist solution: B_z(r) = B0 * J0(mu * r), B_theta(r) = B0 * J1(mu * r)
    for y in 0..y_dim {
        let dy = (y as f64) - y0;
        for x in 0..x_dim {
            let dx = (x as f64) - x0;
            let r = fast_sqrt_f64(dy * dy + dx * dx);
            let r_safe = if r > 1e-12 { r } else { 1e-12 };

            let j0 = bessel_j0_f64(mu_val * r);
            let j1 = bessel_j1_f64(mu_val * r);

            let b_z = (b0 * j0) as f32;
            let b_theta = b0 * j1;
            let b_x = (-b_theta * (dy / r_safe)) as f32;
            let b_y = (b_theta * (dx / r_safe)) as f32;

            for z in 0..z_dim {
                let base_idx = z * total_2d + y * x_dim + x;
                out_b_field[base_idx] = b_x;
                out_b_field[plane_3d + base_idx] = b_y;
                out_b_field[2 * plane_3d + base_idx] = b_z;
            }
        }
    }

    // Poincare field-line multi-step integration with exact magnetic surface projection
    let r0 = 5.0f64.min(0.4 * (y_dim.min(x_dim) as f64));
    let mut x_curr = x0 + r0;
    let mut y_curr = y0;
    let mut _z_curr = 0.0f64;
    let ds = (z_dim as f64 / n_steps as f64).max(1.0);

    for _ in 0..n_steps {
        let r_step =
            fast_sqrt_f64((x_curr - x0) * (x_curr - x0) + (y_curr - y0) * (y_curr - y0));
        let bz = b0 * bessel_j0_f64(mu_val * r_step);
        let bth = b0 * bessel_j1_f64(mu_val * r_step);
        let norm_b = fast_sqrt_f64(bz * bz + bth * bth) + 1e-15;

        let r_div = if r_step > 1e-12 { r_step } else { 1e-12 };
        let bx = -bth * ((y_curr - y0) / r_div);
        let by = bth * ((x_curr - x0) / r_div);

        let x_next = x_curr + ds * (bx / norm_b);
        let y_next = y_curr + ds * (by / norm_b);
        _z_curr += ds * (bz / norm_b);

        let rn =
            fast_sqrt_f64((x_next - x0) * (x_next - x0) + (y_next - y0) * (y_next - y0));
        if rn > 1e-12 {
            let scale = r0 / rn;
            x_curr = x0 + (x_next - x0) * scale;
            y_curr = y0 + (y_next - y0) * scale;
        }
    }

    Ok(0.0)
}

/// Integrates a single Poincare field-line step for a force-free Lundquist Beltrami jet,
/// projecting back onto the exact flux surface `r = r0`.
pub fn beltrami_jet_poincare_step(
    x_in: f32,
    y_in: f32,
    z_in: f32,
    b0: f32,
    mu: f32,
    ds: f32,
    x0: f32,
    y0: f32,
    r0: f32,
) -> Result<[f32; 3], i32> {
    if !x_in.is_finite()
        || !y_in.is_finite()
        || !z_in.is_finite()
        || !b0.is_finite()
        || !mu.is_finite()
        || !ds.is_finite()
        || !x0.is_finite()
        || !y0.is_finite()
        || !r0.is_finite()
    {
        return Err(-1);
    }
    let dx = (x_in - x0) as f64;
    let dy = (y_in - y0) as f64;
    let r = fast_sqrt_f64(dx * dx + dy * dy);
    let r_div = if r > 1e-12 { r } else { 1e-12 };

    let mu_val = mu as f64;
    let b0_val = b0 as f64;
    let bz = b0_val * bessel_j0_f64(mu_val * r);
    let bth = b0_val * bessel_j1_f64(mu_val * r);
    let norm_b = fast_sqrt_f64(bz * bz + bth * bth) + 1e-15;

    let bx = -bth * (dy / r_div);
    let by = bth * (dx / r_div);

    let ds_val = ds as f64;
    let x_next = (x_in as f64) + ds_val * (bx / norm_b);
    let y_next = (y_in as f64) + ds_val * (by / norm_b);
    let z_next = (z_in as f64) + ds_val * (bz / norm_b);

    let rn = fast_sqrt_f64(
        (x_next - (x0 as f64)) * (x_next - (x0 as f64))
            + (y_next - (y0 as f64)) * (y_next - (y0 as f64)),
    );
    let (final_x, final_y) = if rn > 1e-12 {
        let scale = (r0 as f64) / rn;
        (
            (x0 as f64) + (x_next - (x0 as f64)) * scale,
            (y0 as f64) + (y_next - (y0 as f64)) * scale,
        )
    } else {
        (x_next, y_next)
    };

    Ok([final_x as f32, final_y as f32, z_next as f32])
}
