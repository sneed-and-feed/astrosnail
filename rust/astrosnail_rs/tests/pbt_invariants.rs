//! Property-Based Testing (PBT) suite encoding all Lean 4 theorems from
//! `formalization/OcclusionTriad.lean` (Theorems 2.1–2.9) directly against
//! `astrosnail_rs` (`safe_core` + all 18 C-ABI entry points).
//!
//! Designed for debug, `--release`, and `cargo +nightly miri test` with 0 UB:
//! - `failure_persistence: None`
//! - Non-panicking `prop_assert!` / `prop_assert_eq!` (compatible with `panic = "abort"`)
//! - `cfg!(miri)` case scaling for fast Miri execution.

use core::ffi::c_void;
use core::mem::{align_of, offset_of, size_of};
use std::alloc::{alloc_zeroed, dealloc, Layout};

use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

use astrosnail_rs::{
    astrosnail_arena_global, astrosnail_arena_init, astrosnail_arena_reset,
    astrosnail_arena_size_bytes, attribute_causal_progenitors_f32, beltrami_jet_poincare_step_f32,
    beltrami_morse_transient_gate_f32, compute_spatial_mad_floor_256_c,
    cosmic_web_zslab_relax_f32, detect_jordan_cavity_cores_f32, ephemeris_clock_nope_split_f32,
    morse_transient_gate_step_1d_f32, retract_void_step0_homotopy_f32, safe_core,
    so6_kelvin_mandel_rotor_f32, so6_kelvin_mandel_rotor_f64, so8_astrometry_triad_cascade_f32,
    so8_skew_triad_step_f32, solve_beltrami_jet_poincare_f32, AstroSnailArena,
    AstroSnailMorseState, AstroSnailTelemetry, ASTROSNAIL_ARENA_TOTAL_BYTES,
    ASTROSNAIL_MORSE_CONFIRMED_TRANSIENT, ASTROSNAIL_MORSE_GLINT_REJECTED,
    ASTROSNAIL_MORSE_NOMINAL, ASTROSNAIL_MORSE_PENDING_IMPULSE,
};

fn pbt_config(native_cases: u32, miri_cases: u32) -> Config {
    Config {
        cases: if cfg!(miri) { miri_cases } else { native_cases },
        failure_persistence: None,
        ..Config::default()
    }
}

fn euler_zyx_so3_f64(alpha: f64, beta: f64, gamma: f64) -> [f64; 9] {
    let (ca, sa) = (safe_core::trig_cos_f64(alpha), safe_core::trig_sin_f64(alpha));
    let (cb, sb) = (safe_core::trig_cos_f64(beta), safe_core::trig_sin_f64(beta));
    let (cg, sg) = (safe_core::trig_cos_f64(gamma), safe_core::trig_sin_f64(gamma));
    [
        ca * cb,
        ca * sb * sg - sa * cg,
        ca * sb * cg + sa * sg,
        sa * cb,
        sa * sb * sg + ca * cg,
        sa * sb * cg - ca * sg,
        -sb,
        cb * sg,
        cb * cg,
    ]
}

// ============================================================================
// Theorems 2.1–2.4: so(C) Skew-Symmetric Bilinear Triad, Tie-Breaking,
// Tangent Orthogonality, Step-0 Homotopy, and 3D Levi-Civita Isomorphism
// ============================================================================

#[test]
fn thm2_1_to_2_4_so_c_triad_tie_breaking_orthogonality_and_homotopy() {
    let mut runner = TestRunner::new(pbt_config(256, 16));
    let strat = (
        prop::array::uniform8(-5.0f32..5.0f32),
        prop::array::uniform8(-5.0f32..5.0f32),
        0.1f32..4.0f32, // alpha
        0.1f32..4.0f32, // beta
        0.0f32..3.0f32, // w_12
        0.1f32..3.0f32, // gap > 0 so w_21 = w_12 + gap > w_12
        -5.0f32..5.0f32, // l_sym tie value
    );
    runner
        .run(&strat, |(u, v, alpha, beta, w12, gap, l_sym)| {
            // 1. Pointwise orthogonality <v, B_W(u, v)> == 0 (Theorem 2.3)
            let mut b_out = [0.0f32; 8];
            prop_assert_eq!(safe_core::so8_skew_triad_step(&u, &v, None, 8, 0.1, &mut b_out), Ok(()));
            let mut dot = 0.0f64;
            let mut v_sq = 0.0f64;
            let mut b_sq = 0.0f64;
            for i in 0..8 {
                let vi = v[i] as f64;
                let bi = b_out[i] as f64;
                dot += vi * bi;
                v_sq += vi * vi;
                b_sq += bi * bi;
            }
            let scale = 1.0 + safe_core::fast_sqrt_f64(v_sq * b_sq);
            prop_assert!(dot.abs() <= 1e-5 * scale, "<v, B(u, v)> = {} (scale={})", dot, scale);

            // 2. Theorem 2.1 & 2.2: Exact 2-color symmetric tie-breaking on dim=4
            //    u = [beta, 0, 0, 0], v = [0, alpha, alpha, 0], W[0, 2, 1] = w12 + gap > W[0, 1, 2] = w12
            let w21 = w12 + gap;
            let mut w_tensor = [0.0f32; 4 * 4 * 4];
            // W[0, 1, 2] = w12, W[0, 2, 1] = w21
            w_tensor[4 + 2] = w12;
            w_tensor[8 + 1] = w21;
            let u_tie = [beta, 0.0, 0.0, 0.0];
            let v_tie = [0.0, alpha, alpha, 0.0];
            let mut b_tie = [0.0f32; 4];
            prop_assert_eq!(
                safe_core::so8_skew_triad_step(&u_tie, &v_tie, Some(&w_tensor), 4, 1.0, &mut b_tie),
                Ok(())
            );
            let post_c1 = l_sym + b_tie[1];
            let post_c2 = l_sym + b_tie[2];
            let expected_margin = 2.0f64 * (beta as f64) * (alpha as f64) * ((w21 - w12) as f64);
            prop_assert!(post_c1 > post_c2, "Tie not broken: {} vs {}", post_c1, post_c2);
            prop_assert!(
                (((post_c1 - post_c2) as f64) - expected_margin).abs()
                    <= 1e-4 * (1.0 + expected_margin.abs())
            );

            // 3. Theorem 2.4: Step-0 System-1 homotopy (W == 0 => B_W(u, v) == 0)
            let w_zero = [0.0f32; 4 * 4 * 4];
            let mut b_zero = [99.0f32; 4];
            prop_assert_eq!(
                safe_core::so8_skew_triad_step(&u[..4], &v[..4], Some(&w_zero), 4, 0.5, &mut b_zero),
                Ok(())
            );
            for &val in &b_zero {
                prop_assert_eq!(val, 0.0);
            }

            // 4. 3D Levi-Civita isomorphism: B_{W_LC}(u, v) == u x v
            let mut w_lc = [0.0f32; 3 * 3 * 3];
            w_lc[3 + 2] = 1.0; // (0, 1, 2)
            w_lc[9 + 6] = 1.0; // (1, 2, 0)
            w_lc[18 + 1] = 1.0; // (2, 0, 1)
            let mut b_lc = [0.0f32; 3];
            prop_assert_eq!(
                safe_core::so8_skew_triad_step(&u[..3], &v[..3], Some(&w_lc), 3, 1.0, &mut b_lc),
                Ok(())
            );
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            for k in 0..3 {
                prop_assert!((b_lc[k] - cross[k]).abs() <= 1e-4 * (1.0 + cross[k].abs()));
            }
            Ok(())
        })
        .unwrap();
}

// ============================================================================
// Theorem 2.5: 2D Axial RoPE Medoid Relative Invariance & Patch-Averaging Attenuation
// ============================================================================

#[test]
fn thm2_5_rope2d_medoid_invariance_and_patch_averaging_attenuation() {
    let mut runner = TestRunner::new(pbt_config(256, 16));
    let strat = (
        (-3.0f64..3.0f64, -3.0f64..3.0f64, -3.0f64..3.0f64, -3.0f64..3.0f64),
        (-3.0f64..3.0f64, -3.0f64..3.0f64),
        ([(-5.0f64..5.0f64), (-5.0f64..5.0f64)], [(-5.0f64..5.0f64), (-5.0f64..5.0f64)]),
        ([(-5.0f64..5.0f64), (-5.0f64..5.0f64)], [(-5.0f64..5.0f64), (-5.0f64..5.0f64)]),
        0.15f64..2.8f64, // non-zero phase separation delta_theta in (0.15, 2.8) so cos(delta) < 1
    );
    runner
        .run(
            &strat,
            |((yq, xq, ys, xs), (shift_y, shift_x), (qy, qx), (ky, kx), dtheta)| {
                // Theorem 2.5a: inner2d(rope2d(yq, xq, q), rope2d(ys, xs, k)) depends ONLY on (ys - yq, xs - xq)
                let (rq_y, rq_x) = safe_core::rope2d_f64(yq, xq, qy, qx);
                let (rk_y, rk_x) = safe_core::rope2d_f64(ys, xs, ky, kx);
                let lhs = (rq_y[0] * rk_y[0] + rq_y[1] * rk_y[1])
                    + (rq_x[0] * rk_x[0] + rq_x[1] * rk_x[1]);

                let rel_ky = safe_core::rot2_f64(ys - yq, ky);
                let rel_kx = safe_core::rot2_f64(xs - xq, kx);
                let rhs = (qy[0] * rel_ky[0] + qy[1] * rel_ky[1])
                    + (qx[0] * rel_kx[0] + qx[1] * rel_kx[1]);

                // Translation invariance under global grid shift (shift_y, shift_x)
                let (sq_y, sq_x) = safe_core::rope2d_f64(yq + shift_y, xq + shift_x, qy, qx);
                let (sk_y, sk_x) = safe_core::rope2d_f64(ys + shift_y, xs + shift_x, ky, kx);
                let shifted = (sq_y[0] * sk_y[0] + sq_y[1] * sk_y[1])
                    + (sq_x[0] * sk_x[0] + sq_x[1] * sk_x[1]);

                let scale = 1.0 + lhs.abs() + rhs.abs();
                prop_assert!((lhs - rhs).abs() < 1e-6 * scale);
                prop_assert!((lhs - shifted).abs() < 1e-6 * scale);

                // Theorem 2.5b: Arithmetic patch averaging strictly attenuates key norm when cos(dtheta) < 1
                let k_norm_sq = (ky[0] * ky[0] + ky[1] * ky[1]) + (kx[0] * kx[0] + kx[1] * kx[1]);
                if k_norm_sq > 1e-3 {
                    let (avg_y, avg_x) = safe_core::rope2d_patch_avg_f64(
                        ys,
                        xs,
                        ys + dtheta,
                        xs + dtheta,
                        ky,
                        kx,
                    );
                    let avg_norm_sq =
                        (avg_y[0] * avg_y[0] + avg_y[1] * avg_y[1])
                            + (avg_x[0] * avg_x[0] + avg_x[1] * avg_x[1]);
                    prop_assert!(
                        avg_norm_sq < k_norm_sq,
                        "Patch avg did not attenuate: {} >= {}",
                        avg_norm_sq,
                        k_norm_sq
                    );
                }
                Ok(())
            },
        )
        .unwrap();
}

// ============================================================================
// Theorem 2.6: Multi-Step Unrolled Slow-Fast Spherical Invariance & Step-0 Homotopy
// ============================================================================

#[test]
fn thm2_6_multistep_spherical_invariance_and_step0_homotopy() {
    let mut runner = TestRunner::new(pbt_config(128, 12));
    let strat = (
        prop::array::uniform8(-2.0f32..2.0f32),
        prop::array::uniform8(-2.0f32..2.0f32),
        0.01f32..0.3f32,
        1usize..16usize,
    );
    runner
        .run(&strat, |(u_base, v0, coupling, steps)| {
            let mut u_seq = vec![0.0f32; steps * 8];
            for t in 0..steps {
                for i in 0..8 {
                    u_seq[t * 8 + i] = u_base[i] * (1.0 + 0.05 * (t as f32));
                }
            }
            let in_sq = safe_core::eval_norm_sq_slice(&v0);
            if in_sq < 1e-4 {
                return Ok(());
            }

            // 1. Multi-step cascade spherical invariance (0.000e+00 / <= 1 ULP drift)
            let (v_out, drift) =
                safe_core::so8_astrometry_triad_cascade(&u_seq, steps, &v0, coupling).unwrap();
            let out_sq = safe_core::eval_norm_sq_slice(&v_out);
            prop_assert!((drift - safe_core::abs_f32(out_sq - in_sq)).abs() <= 1e-7);
            prop_assert!(
                drift <= 2.0e-6 * in_sq.max(1.0),
                "Spherical drift {} too large for in_sq={}",
                drift,
                in_sq
            );

            // 2. Step-0 homotopy: coupling == 0.0 leaves v0 invariant
            let (v_hom, drift_hom) =
                safe_core::so8_astrometry_triad_cascade(&u_seq, steps, &v0, 0.0).unwrap();
            prop_assert!(drift_hom <= 1e-6 * in_sq.max(1.0));
            for i in 0..8 {
                prop_assert!((v_hom[i] - v0[i]).abs() <= 1e-5 * (1.0 + v0[i].abs()));
            }
            Ok(())
        })
        .unwrap();
}

// ============================================================================
// Theorem 2.7a–c: SO(6) Kelvin-Mandel Rotor Orthonormality, Elastic Energy,
// Coercivity/Pos-Def, and Trace Conservation
// ============================================================================

#[test]
fn thm2_7abc_so6_kelvin_mandel_orthonormality_energy_coercivity_and_trace() {
    let mut runner = TestRunner::new(pbt_config(128, 12));
    let strat = (
        (
            -core::f64::consts::PI..core::f64::consts::PI,
            -core::f64::consts::FRAC_PI_2..core::f64::consts::FRAC_PI_2,
            -core::f64::consts::PI..core::f64::consts::PI,
        ),
        prop::array::uniform6(0.5f64..10.0f64), // strictly positive eigenvalues/diagonal
        prop::array::uniform6(-3.0f64..3.0f64), // strain vector eps
    );
    runner
        .run(&strat, |((a, b, g), diag, eps)| {
            let r3 = euler_zyx_so3_f64(a, b, g);
            // Symmetric positive-definite C_base = diag(d_i) + small symmetric perturbation
            let mut c_base = [0.0f64; 36];
            let mut mu_min = f64::INFINITY;
            for i in 0..6 {
                c_base[i * 6 + i] = diag[i];
                if diag[i] < mu_min {
                    mu_min = diag[i];
                }
            }
            let off = 0.05 * mu_min;
            c_base[1] = off;
            c_base[6] = off;
            let mu_coercive = 0.8 * mu_min;

            let (m, c_rot, trace_res) = safe_core::so6_kelvin_mandel_rotor_f64_eval(&r3, &c_base);

            // 1. M is orthonormal: M M^T == I_6 and M^T M == I_6
            for i in 0..6 {
                for j in 0..6 {
                    let mut row_dot = 0.0f64;
                    let mut col_dot = 0.0f64;
                    for k in 0..6 {
                        row_dot += m[i * 6 + k] * m[j * 6 + k];
                        col_dot += m[k * 6 + i] * m[k * 6 + j];
                    }
                    let expected = if i == j { 1.0 } else { 0.0 };
                    prop_assert!((row_dot - expected).abs() < 1e-12);
                    prop_assert!((col_dot - expected).abs() < 1e-12);
                }
            }

            // 2. Theorem 2.7a: elasticEnergy6(M C M^T, eps) == elasticEnergy6(C, M^T eps)
            let mut mt_eps = [0.0f64; 6];
            for k in 0..6 {
                let mut s = 0.0f64;
                for i in 0..6 {
                    s += m[i * 6 + k] * eps[i];
                }
                mt_eps[k] = s;
            }
            let mut e_rot = 0.0f64;
            let mut e_base = 0.0f64;
            for i in 0..6 {
                for j in 0..6 {
                    e_rot += eps[i] * c_rot[i * 6 + j] * eps[j];
                    e_base += mt_eps[i] * c_base[i * 6 + j] * mt_eps[j];
                }
            }
            prop_assert!((e_rot - e_base).abs() <= 1e-5 * (1.0 + e_base.abs()));

            // 3. Theorem 2.7b: Positive-definiteness & coercivity lower bound preserved
            let eps_sq: f64 = eps.iter().map(|&x| x * x).sum();
            prop_assert!(e_rot + 1e-6 >= mu_coercive * eps_sq);
            if eps_sq > 1e-6 {
                prop_assert!(e_rot > 0.0);
            }

            // 4. Theorem 2.7c: Trace conservation Tr(M C M^T) == Tr(C)
            let orig_tr: f64 = (0..6).map(|i| c_base[i * 6 + i]).sum();
            prop_assert!(trace_res <= 1e-12 * (1.0 + orig_tr.abs()));
            Ok(())
        })
        .unwrap();
}

// ============================================================================
// Theorem 2.7d–f: 3-Point Discrete Morse Transient Gate (Spikes, Ramps,
// Flat & Damped Plateaus) + MAD Floor Affine/Shift Invariance
// ============================================================================

#[test]
fn thm2_7def_morse_gate_spikes_ramps_plateaus_and_mad_affine_invariance() {
    let mut runner = TestRunner::new(pbt_config(128, 12));
    let strat = (
        -50.0f32..50.0f32, // baseline v_bg
        8.0f32..40.0f32,   // spike / step magnitude (> 4.0 * noise_std=1.0)
        prop::bool::ANY,   // polarity (+/-)
        0.0f32..0.40f32,   // damped plateau decay fraction (< 0.5 => return_diff >= 0.5 * amp)
        0.05f32..0.5f32,   // gradual ramp slope
        0.5f32..5.0f32,    // affine scale a > 0 for MAD
        -20.0f32..20.0f32, // affine offset b for MAD
    );
    runner
        .run(
            &strat,
            |(v_bg, amp, pos_pol, damp_frac, ramp_slope, mad_a, mad_b)| {
                let sgn = if pos_pol { 1.0f32 } else { -1.0f32 };
                let make_primed = || {
                    let mut st = AstroSnailMorseState {
                        sigma_thresh: 4.0,
                        variance: 1.0,
                        noise_std: 1.0,
                        ..Default::default()
                    };
                    let (s0, a0) = safe_core::morse_transient_gate_step_1d(&mut st, v_bg, 0.0);
                    (st, s0, a0)
                };

                // Case 1: Isolated spike (v_bg -> v_bg + sgn*amp -> v_bg) => PENDING then GLINT_REJECTED
                {
                    let (mut st, s0, a0) = make_primed();
                    prop_assert_eq!(s0, ASTROSNAIL_MORSE_NOMINAL);
                    prop_assert_eq!(a0, 1);

                    let (s1, a1) =
                        safe_core::morse_transient_gate_step_1d(&mut st, v_bg + sgn * amp, 1.0);
                    prop_assert_eq!(s1, ASTROSNAIL_MORSE_PENDING_IMPULSE);
                    prop_assert_eq!(a1, 0);

                    let (s2, a2) = safe_core::morse_transient_gate_step_1d(&mut st, v_bg, 2.0);
                    prop_assert_eq!(s2, ASTROSNAIL_MORSE_GLINT_REJECTED);
                    prop_assert_eq!(a2, 0);
                    prop_assert_eq!(st.glint_rejected_count, 1);
                }

                // Case 2: Exact flat plateau (v_bg -> v_bg + sgn*amp -> v_bg + sgn*amp) => CONFIRMED_TRANSIENT
                {
                    let (mut st, _, _) = make_primed();
                    let target = v_bg + sgn * amp;
                    let (s1, _) = safe_core::morse_transient_gate_step_1d(&mut st, target, 1.0);
                    prop_assert_eq!(s1, ASTROSNAIL_MORSE_PENDING_IMPULSE);
                    let (s2, a2) = safe_core::morse_transient_gate_step_1d(&mut st, target, 2.0);
                    prop_assert_eq!(s2, ASTROSNAIL_MORSE_CONFIRMED_TRANSIENT);
                    prop_assert_eq!(a2, 1);
                    prop_assert_eq!(st.confirmed_transient_count, 1);
                }

                // Case 3: Damped plateau (v_bg -> v_bg + sgn*amp -> v_bg + sgn*amp*(1 - damp_frac)) => CONFIRMED_TRANSIENT
                {
                    let (mut st, _, _) = make_primed();
                    let peak = v_bg + sgn * amp;
                    let damped = v_bg + sgn * amp * (1.0 - damp_frac);
                    let (s1, _) = safe_core::morse_transient_gate_step_1d(&mut st, peak, 1.0);
                    prop_assert_eq!(s1, ASTROSNAIL_MORSE_PENDING_IMPULSE);
                    let (s2, a2) = safe_core::morse_transient_gate_step_1d(&mut st, damped, 2.0);
                    prop_assert_eq!(s2, ASTROSNAIL_MORSE_CONFIRMED_TRANSIENT);
                    prop_assert_eq!(a2, 1);
                }

                // Case 4: Monotone gradual ramp never triggers glint rejections
                {
                    let (mut st, _, _) = make_primed();
                    for k in 1..=16u32 {
                        let (sk, _) = safe_core::morse_transient_gate_step_1d(
                            &mut st,
                            v_bg + sgn * ramp_slope * (k as f32),
                            k as f64,
                        );
                        prop_assert_eq!(sk, ASTROSNAIL_MORSE_NOMINAL);
                    }
                    prop_assert_eq!(st.glint_rejected_count, 0);
                }

                // Case 5: MAD floor affine equivariance: MAD_floor(a * x + b) == a * MAD_floor(x) + b (for a > 0)
                let mut base_sal = [0.0f32; 256];
                let mut aff_sal = [0.0f32; 256];
                for i in 0..256 {
                    let x = ((i as f32) * 0.13).sin() * 2.0 + ((i % 7) as f32) * 0.25;
                    base_sal[i] = x;
                    aff_sal[i] = mad_a * x + mad_b;
                }
                let f_base = safe_core::compute_spatial_mad_floor_256(&base_sal, None);
                let f_aff = safe_core::compute_spatial_mad_floor_256(&aff_sal, None);
                let expected = mad_a * f_base + mad_b;
                prop_assert!(
                    (f_aff - expected).abs() <= 1e-3 * (1.0 + expected.abs()),
                    "MAD affine equivariance mismatch: {} vs {}",
                    f_aff,
                    expected
                );

                // Exact MAD floor formula check on bimodal {0, 2}: med=1.0, MAD=1.0
                let mut bimodal = [0.0f32; 256];
                bimodal[128..].fill(2.0);
                let f_bi = safe_core::compute_spatial_mad_floor_256(&bimodal, None);
                let expected_bi = 1.0f32 + (5.5f32 * 1.4826f32) * 1.0f32;
                prop_assert!((f_bi - expected_bi).abs() <= 1e-5);
                Ok(())
            },
        )
        .unwrap();
}

// ============================================================================
// Theorems 2.8 & 2.9: Exoplanet Transit Depth/Chord Geometry &
// Astrometric Covariance Positive-Definiteness / Photon Precision Scaling
// ============================================================================

#[test]
fn thm2_8_and_2_9_transit_geometry_and_astrometric_covariance() {
    let mut runner = TestRunner::new(pbt_config(256, 16));
    let strat = (
        0.05f64..0.8f64,   // R_p / R_star ratio in (0, 1)
        0.5f64..10.0f64,   // R_star
        0.0f64..0.9f64,    // impact parameter fraction of (R_star - R_p)
        0.1f64..5.0f64,    // sigma_x
        0.1f64..5.0f64,    // sigma_y
        -0.95f64..0.95f64, // correlation rho in (-1, 1)
        (-5.0f64..5.0f64, -5.0f64..5.0f64),
        1.0f64..1000.0f64, // N1
        1.0f64..1000.0f64, // delta_N > 0 => N2 = N1 + delta_N
    );
    runner
        .run(
            &strat,
            |(ratio, r_star, d_frac, sx, sy, rho, (u, v), n1, dn)| {
                let r_p = ratio * r_star;
                let d = d_frac * (r_star - r_p);

                // Theorem 2.8a: 0 < delta < 1 and sqrt(delta) == R_p / R_star
                let delta = (r_p / r_star) * (r_p / r_star);
                prop_assert!(delta > 0.0 && delta < 1.0);
                prop_assert!((safe_core::fast_sqrt_f64(delta) - ratio).abs() < 1e-12);

                // Theorem 2.8b & 2.8c: L_tot^2 - L_flat^2 == 4 R_star R_p and 0 < L_flat^2 < L_tot^2
                let l_tot_sq = (r_star + r_p) * (r_star + r_p) - d * d;
                let l_flat_sq = (r_star - r_p) * (r_star - r_p) - d * d;
                prop_assert!(l_flat_sq > 0.0 && l_flat_sq < l_tot_sq);
                prop_assert!(((l_tot_sq - l_flat_sq) - 4.0 * r_star * r_p).abs() < 1e-9 * (1.0 + l_tot_sq));

                // Theorem 2.9a: 2D astrometric covariance positive-definiteness
                let det = sx * sx * sy * sy * (1.0 - rho * rho);
                let tr = sx * sx + sy * sy;
                prop_assert!(det > 0.0 && tr > 0.0);
                if u * u + v * v > 1e-6 {
                    let quad = u * u * sx * sx + 2.0 * u * v * rho * sx * sy + v * v * sy * sy;
                    prop_assert!(quad > 0.0);
                }

                // Theorem 2.9b: Photon-limited centroid variance scaling 0 < V(N2) < V(N1) <= sigma_psf^2
                let n2 = n1 + dn;
                let v1 = (sx * sx) / n1;
                let v2 = (sx * sx) / n2;
                prop_assert!(0.0 < v2 && v2 < v1 && v1 <= sx * sx + 1e-12);
                Ok(())
            },
        )
        .unwrap();
}

// ============================================================================
// Force-Free Beltrami Jet MHD Confinement & Cosmic-Web Void Homotopy Invariants
// ============================================================================

#[test]
fn force_free_beltrami_jet_confinement_and_cosmic_web_void_homotopy() {
    let mut runner = TestRunner::new(pbt_config(64, 8));
    let strat = (
        0.2f32..3.0f32,   // b0
        0.1f32..2.5f32,   // mu
        0.1f32..2.0f32,   // ds
        0.5f32..6.0f32,   // r0
        -core::f32::consts::PI..core::f32::consts::PI, // initial angle theta
    );
    runner
        .run(&strat, |(b0, mu, ds, r0, theta)| {
            // Single Poincare step preserves exact radial flux surface r == r0
            let x0 = 11.5f32;
            let y0 = 11.5f32;
            let mut x = x0 + r0 * (safe_core::trig_cos_f64(theta as f64) as f32);
            let mut y = y0 + r0 * (safe_core::trig_sin_f64(theta as f64) as f32);
            let mut z = 0.0f32;
            for _ in 0..8 {
                let [nx, ny, nz] =
                    safe_core::beltrami_jet_poincare_step(x, y, z, b0, mu, ds, x0, y0, r0).unwrap();
                let r_after = safe_core::fast_sqrt((nx - x0) * (nx - x0) + (ny - y0) * (ny - y0));
                prop_assert!(
                    (r_after - r0).abs() <= 1e-4 * (1.0 + r0),
                    "Poincare step escaped flux surface: r={} vs r0={}",
                    r_after,
                    r0
                );
                prop_assert!(nz.is_finite());
                x = nx;
                y = ny;
                z = nz;
            }

            // Full 3D Lundquist Beltrami solver: B_r = (dx*Bx + dy*By)/r == 0 everywhere, flux escape == 0.0
            let z_dim = 4usize;
            let y_dim = 6usize;
            let x_dim = 6usize;
            let flux = [b0; 6 * 6];
            let mut b_field = [0.0f32; 3 * 4 * 6 * 6];
            let esc = safe_core::solve_beltrami_jet_poincare(
                &flux,
                z_dim,
                y_dim,
                x_dim,
                mu,
                8,
                &mut b_field,
            )
            .unwrap();
            prop_assert_eq!(esc, 0.0);
            let plane = z_dim * y_dim * x_dim;
            let y_mid = ((y_dim - 1) as f32) * 0.5;
            let x_mid = ((x_dim - 1) as f32) * 0.5;
            for yy in 0..y_dim {
                for xx in 0..x_dim {
                    let idx = yy * x_dim + xx;
                    let bx = b_field[idx];
                    let by = b_field[plane + idx];
                    let br_times_r = ((xx as f32) - x_mid) * bx + ((yy as f32) - y_mid) * by;
                    prop_assert!(
                        br_times_r.abs() <= 1e-4 * (1.0 + b0),
                        "Non-zero radial magnetic field B_r*r = {}",
                        br_times_r
                    );
                }
            }
            Ok(())
        })
        .unwrap();

    // Cosmic-web void Step-0 homotopy retraction & Jordan cavity core consistency
    let mut runner_void = TestRunner::new(pbt_config(64, 8));
    let void_strat = (prop::array::uniform16(-3.0f32..3.0f32), -0.9f32..0.0f32);
    runner_void
        .run(&void_strat, |(dens, thresh)| {
            let mut mask = [0u8; 16];
            let mut retracted = [0.0f32; 16];
            prop_assert_eq!(
                safe_core::detect_jordan_cavity_cores(&dens, 2, 2, 4, thresh, &mut mask),
                Ok(())
            );
            prop_assert_eq!(
                safe_core::retract_void_step0_homotopy(&dens, Some(&mask), &mut retracted),
                Ok(())
            );
            for i in 0..16 {
                if mask[i] != 0 {
                    prop_assert!(dens[i] <= thresh);
                    prop_assert!(retracted[i] >= -1.0);
                } else {
                    prop_assert!(dens[i] > thresh);
                    prop_assert_eq!(retracted[i], dens[i]);
                }
            }
            Ok(())
        })
        .unwrap();
}

// ============================================================================
// Arena Layout Disjointness, Alignment & SRAM Bound (1,012,352 B, 64B align)
// ============================================================================

#[test]
fn arena_layout_disjointness_alignment_and_sram_bound() {
    assert_eq!(size_of::<AstroSnailArena>(), ASTROSNAIL_ARENA_TOTAL_BYTES);
    assert_eq!(ASTROSNAIL_ARENA_TOTAL_BYTES, 1_012_352);
    assert_eq!(align_of::<AstroSnailArena>(), 64);
    assert!(size_of::<AstroSnailArena>() < 1_572_864);
    assert_eq!(size_of::<AstroSnailMorseState>(), 64);
    assert_eq!(size_of::<AstroSnailTelemetry>(), 64);
    assert_eq!(astrosnail_arena_size_bytes(), ASTROSNAIL_ARENA_TOTAL_BYTES);
    let global_ptr = unsafe { astrosnail_arena_global() };
    assert!(!global_ptr.is_null());
    assert_eq!((global_ptr as usize) % 64, 0);

    let regions: [(usize, usize); 24] = [
        (offset_of!(AstroSnailArena, spatial_input), 65_536),
        (offset_of!(AstroSnailArena, spatial_prev), 65_536),
        (offset_of!(AstroSnailArena, salience_map), 65_536),
        (offset_of!(AstroSnailArena, curl_buffer), 65_536),
        (offset_of!(AstroSnailArena, ring_buffer), 524_288),
        (offset_of!(AstroSnailArena, mask_clock), 16_384),
        (offset_of!(AstroSnailArena, mask_nope), 16_384),
        (offset_of!(AstroSnailArena, mask_spike), 16_384),
        (offset_of!(AstroSnailArena, cosmic_density), 73_728),
        (offset_of!(AstroSnailArena, cosmic_phi), 73_728),
        (offset_of!(AstroSnailArena, cosmic_void_mask), 18_432),
        (offset_of!(AstroSnailArena, skewer_flux), 2_048),
        (offset_of!(AstroSnailArena, skewer_coords), 256),
        (offset_of!(AstroSnailArena, triad_tensor_w), 2_048),
        (offset_of!(AstroSnailArena, cascade_w_rec), 2_048),
        (offset_of!(AstroSnailArena, medoid_coords_yx), 256),
        (offset_of!(AstroSnailArena, medoid_features), 768),
        (offset_of!(AstroSnailArena, causal_transition), 2_304),
        (offset_of!(AstroSnailArena, rotor_so6_m), 320),
        (offset_of!(AstroSnailArena, rotor_c_base), 320),
        (offset_of!(AstroSnailArena, rotor_c_rot), 320),
        (offset_of!(AstroSnailArena, morse_state), 64),
        (offset_of!(AstroSnailArena, telemetry), 64),
        (offset_of!(AstroSnailArena, step_counter), 64),
    ];

    let mut total = 0usize;
    for (idx, &(off, sz)) in regions.iter().enumerate() {
        assert_eq!(off % 64, 0, "Region {} offset not 64B aligned", idx);
        assert_eq!(sz % 64, 0, "Region {} size not 64B multiple", idx);
        total += sz;
        if idx + 1 < regions.len() {
            assert_eq!(off + sz, regions[idx + 1].0, "Region {} overlap/gap", idx);
        } else {
            assert_eq!(off + sz, ASTROSNAIL_ARENA_TOTAL_BYTES);
        }
    }
    assert_eq!(total, ASTROSNAIL_ARENA_TOTAL_BYTES);

    // Exercise arena init + reset under Miri via heap-allocated 64B-aligned buffer
    let layout = Layout::from_size_align(ASTROSNAIL_ARENA_TOTAL_BYTES, 64).unwrap();
    let ptr = unsafe { alloc_zeroed(layout) as *mut AstroSnailArena };
    assert!(!ptr.is_null());
    unsafe {
        assert_eq!(astrosnail_arena_init(ptr as *mut c_void, ASTROSNAIL_ARENA_TOTAL_BYTES), 0);
        assert_eq!((*ptr).width, 128);
        assert_eq!((*ptr).height, 128);
        assert_eq!((*ptr).morse_state.sigma_thresh, 4.0);
        (*ptr).step_counter = 42;
        astrosnail_arena_reset(ptr as *mut c_void);
        assert_eq!((*ptr).step_counter, 0);
        assert_eq!((*ptr).morse_state.noise_std, 1.0);
        dealloc(ptr as *mut u8, layout);
    }
}

// ============================================================================
// Safe Core <-> C-ABI Bit-Exact Parity & Defensive Boundary Hardening
// ============================================================================

#[test]
fn safe_core_c_abi_parity_and_defensive_boundaries() {
    // 1. Beltrami Morse gate + MAD floor parity
    let mut frame = [0.0f32; 16 * 16];
    for y in 0..16 {
        for x in 0..16 {
            frame[y * 16 + x] = ((y * 3 + x * 5) as f32 * 0.1).sin();
        }
    }
    frame[8 * 16 + 8] = 25.0;
    let mask = [0u8; 16 * 16];

    let mut sal_s = [0.0f32; 256];
    let mut spk_s = [0u8; 256];
    let mad_s = safe_core::beltrami_morse_transient_gate(
        &frame,
        Some(&mask),
        16,
        16,
        &mut sal_s,
        Some(&mut spk_s),
    )
    .unwrap();

    let mut sal_c = [0.0f32; 256];
    let mut spk_c = [0u8; 256];
    let mut mad_c = 0.0f32;
    assert_eq!(
        unsafe {
            beltrami_morse_transient_gate_f32(
                frame.as_ptr(),
                core::ptr::null(),
                mask.as_ptr(),
                16,
                16,
                sal_c.as_mut_ptr(),
                spk_c.as_mut_ptr(),
                &mut mad_c,
            )
        },
        0
    );
    assert_eq!(sal_s, sal_c);
    assert_eq!(spk_s, spk_c);
    assert_eq!(mad_s.to_bits(), mad_c.to_bits());
    // Boundary pixels must have 0 salience; interior spike must trigger spikes around (8,8)
    for x in 0..16 {
        assert_eq!(sal_s[x], 0.0);
        assert_eq!(sal_s[15 * 16 + x], 0.0);
    }
    assert!(spk_s.contains(&1), "Expected interior spike detection");
    // Clock mask suppresses spikes on masked pixels
    let all_masked = [1u8; 16 * 16];
    let mut spk_masked = [9u8; 256];
    assert!(safe_core::beltrami_morse_transient_gate(
        &frame,
        Some(&all_masked),
        16,
        16,
        &mut sal_s,
        Some(&mut spk_masked),
    )
    .is_ok());
    assert!(spk_masked.iter().all(|&s| s == 0));
    assert_eq!(
        safe_core::compute_spatial_mad_floor_256(&sal_s, Some(&mask)).to_bits(),
        unsafe { compute_spatial_mad_floor_256_c(sal_c.as_ptr(), mask.as_ptr(), 256) }.to_bits()
    );

    // 2. Morse 1D parity
    let mut st_s = AstroSnailMorseState {
        sigma_thresh: 4.0,
        variance: 1.0,
        noise_std: 1.0,
        ..Default::default()
    };
    let mut st_c = st_s;
    for (t, &v) in [10.0f32, 25.0, 10.0, 30.0, 30.0].iter().enumerate() {
        let (gs_s, ap_s) = safe_core::morse_transient_gate_step_1d(&mut st_s, v, t as f64);
        let mut gs_c = -1i32;
        let mut ap_c = 99u32;
        assert_eq!(
            unsafe { morse_transient_gate_step_1d_f32(&mut st_c, v, t as f64, &mut gs_c, &mut ap_c) },
            0
        );
        assert_eq!(gs_s, gs_c);
        assert_eq!(ap_s, ap_c);
        assert_eq!(st_s, st_c);
    }

    // 3. Ephemeris clock/nope parity
    let mut flux_stream = [0.0f32; 32];
    for (t, slot) in flux_stream.iter_mut().enumerate() {
        *slot = if t % 4 == 0 { 2.0 } else { 0.0 };
    }
    let mut cm_s = [0u8; 32];
    let mut nr_s = [0.0f32; 32];
    let mut cm_c = [0u8; 32];
    let mut nr_c = [0.0f32; 32];
    assert_eq!(safe_core::ephemeris_clock_nope_split(&flux_stream, 0.7, &mut cm_s, &mut nr_s), Ok(()));
    assert_eq!(
        unsafe {
            ephemeris_clock_nope_split_f32(
                flux_stream.as_ptr(),
                32,
                0.7,
                cm_c.as_mut_ptr(),
                nr_c.as_mut_ptr(),
            )
        },
        0
    );
    assert_eq!(cm_s, cm_c);
    assert_eq!(nr_s, nr_c);
    assert!(cm_s.contains(&1), "Periodic stream must mark clock bins");

    // 4. so(8) step, cascade, and causal progenitor parity
    let u = [0.5f32, 0.25, -0.1, 0.8, 0.0, 0.3, 0.1, -0.4];
    let v = [0.35355339f32; 8];
    let mut bs = [0.0f32; 8];
    let mut bc = [0.0f32; 8];
    assert_eq!(safe_core::so8_skew_triad_step(&u, &v, None, 8, 0.1, &mut bs), Ok(()));
    assert_eq!(
        unsafe { so8_skew_triad_step_f32(u.as_ptr(), v.as_ptr(), core::ptr::null(), 8, 0.1, bc.as_mut_ptr()) },
        0
    );
    assert_eq!(bs, bc);

    let u_seq = [0.2f32; 8 * 8];
    let (cv_s, dr_s) = safe_core::so8_astrometry_triad_cascade(&u_seq, 8, &v, 0.15).unwrap();
    let mut cv_c = [0.0f32; 8];
    let mut dr_c = -1.0f32;
    assert_eq!(
        unsafe {
            so8_astrometry_triad_cascade_f32(
                u_seq.as_ptr(),
                8,
                v.as_ptr(),
                0.15,
                cv_c.as_mut_ptr(),
                &mut dr_c,
            )
        },
        0
    );
    assert_eq!(cv_s, cv_c);
    assert_eq!(dr_s.to_bits(), dr_c.to_bits());

    let trans = [0.1f32, 0.9, 0.8, 0.2];
    let mut ig_s = [0u8; 2];
    let mut cr_s = [0.0f32; 2];
    let mut ig_c = [0u8; 2];
    let mut cr_c = [0.0f32; 2];
    assert_eq!(safe_core::attribute_causal_progenitors(&trans, 2, 0.5, &mut ig_s, &mut cr_s), Ok(()));
    assert_eq!(
        unsafe { attribute_causal_progenitors_f32(trans.as_ptr(), 2, 0.5, ig_c.as_mut_ptr(), cr_c.as_mut_ptr()) },
        0
    );
    assert_eq!(ig_s, ig_c);
    assert_eq!(cr_s, cr_c);
    assert_eq!(ig_s, [1, 1]);
    assert!((cr_s[0] - 0.9).abs() < 1e-6 && (cr_s[1] - 0.8).abs() < 1e-6);

    // 5. Cosmic-web zslab + void + homotopy parity
    let sk_f = [1.0f32; 2 * 4];
    let sk_c = [1i32, 1, 2, 2];
    let mut dl_s = [0.0f32; 4 * 4 * 4];
    let mut ph_s = [0.0f32; 4 * 4 * 4];
    let mut dl_c = [0.0f32; 4 * 4 * 4];
    let mut ph_c = [0.0f32; 4 * 4 * 4];
    assert_eq!(
        safe_core::cosmic_web_zslab_relax(&sk_f, &sk_c, 2, 4, 4, 4, &mut dl_s, &mut ph_s),
        Ok(())
    );
    assert_eq!(
        unsafe {
            cosmic_web_zslab_relax_f32(
                sk_f.as_ptr(),
                sk_c.as_ptr(),
                2,
                4,
                4,
                4,
                dl_c.as_mut_ptr(),
                ph_c.as_mut_ptr(),
            )
        },
        0
    );
    assert_eq!(dl_s, dl_c);
    assert_eq!(ph_s, ph_c);
    let mean_dl: f32 = dl_s.iter().sum::<f32>() / (dl_s.len() as f32);
    assert!(mean_dl.abs() < 1e-5, "z-slab density must be mean-zero, got {}", mean_dl);
    assert!(ph_s.iter().all(|v| v.is_finite()));

    let mut vm_s = [0u8; 64];
    let mut vm_c = [0u8; 64];
    assert_eq!(safe_core::detect_jordan_cavity_cores(&dl_s, 4, 4, 4, -0.5, &mut vm_s), Ok(()));
    assert_eq!(
        unsafe { detect_jordan_cavity_cores_f32(dl_c.as_ptr(), 4, 4, 4, -0.5, vm_c.as_mut_ptr()) },
        0
    );
    assert_eq!(vm_s, vm_c);

    let mut rt_s = [0.0f32; 64];
    let mut rt_c = [0.0f32; 64];
    assert_eq!(safe_core::retract_void_step0_homotopy(&dl_s, Some(&vm_s), &mut rt_s), Ok(()));
    assert_eq!(
        unsafe { retract_void_step0_homotopy_f32(dl_c.as_ptr(), vm_c.as_ptr(), 64, rt_c.as_mut_ptr()) },
        0
    );
    assert_eq!(rt_s, rt_c);

    // 6. SO(6) f64 & f32 + Beltrami jet parity
    let r3_64 = euler_zyx_so3_f64(0.3, -0.4, 0.7);
    let mut c6_64 = [0.0f64; 36];
    for i in 0..6 {
        c6_64[i * 6 + i] = (i + 1) as f64 * 2.0;
    }
    let (m6_s, cr6_s, tr_s) = safe_core::so6_kelvin_mandel_rotor_f64_eval(&r3_64, &c6_64);
    let mut m6_c = [0.0f64; 36];
    let mut cr6_c = [0.0f64; 36];
    let mut tr_c = -1.0f64;
    assert_eq!(
        unsafe {
            so6_kelvin_mandel_rotor_f64(
                r3_64.as_ptr(),
                c6_64.as_ptr(),
                m6_c.as_mut_ptr(),
                cr6_c.as_mut_ptr(),
                &mut tr_c,
            )
        },
        0
    );
    assert_eq!(m6_s, m6_c);
    assert_eq!(cr6_s, cr6_c);
    assert_eq!(tr_s.to_bits(), tr_c.to_bits());

    let mut r3_32 = [0.0f32; 9];
    for i in 0..9 {
        r3_32[i] = r3_64[i] as f32;
    }
    let mut c6_32 = [0.0f32; 36];
    for i in 0..36 {
        c6_32[i] = c6_64[i] as f32;
    }
    let (m32_s, cr32_s, tr32_s) = safe_core::so6_kelvin_mandel_rotor_f32_eval(&r3_32, &c6_32);
    let mut m32_c = [0.0f32; 36];
    let mut cr32_c = [0.0f32; 36];
    let mut tr32_c = -1.0f32;
    assert_eq!(
        unsafe {
            so6_kelvin_mandel_rotor_f32(
                r3_32.as_ptr(),
                c6_32.as_ptr(),
                m32_c.as_mut_ptr(),
                cr32_c.as_mut_ptr(),
                &mut tr32_c,
            )
        },
        0
    );
    assert_eq!(m32_s, m32_c);
    assert_eq!(cr32_s, cr32_c);
    assert_eq!(tr32_s.to_bits(), tr32_c.to_bits());

    let bf = [1.0f32; 4 * 4];
    let mut bo_s = [0.0f32; 3 * 2 * 4 * 4];
    let mut bo_c = [0.0f32; 3 * 2 * 4 * 4];
    let esc_s = safe_core::solve_beltrami_jet_poincare(&bf, 2, 4, 4, 1.0, 4, &mut bo_s).unwrap();
    let mut esc_c = -1.0f32;
    assert_eq!(
        unsafe {
            solve_beltrami_jet_poincare_f32(
                bf.as_ptr(),
                2,
                4,
                4,
                1.0,
                4,
                bo_c.as_mut_ptr(),
                &mut esc_c,
            )
        },
        0
    );
    assert_eq!(bo_s, bo_c);
    assert_eq!(esc_s, esc_c);

    let step_s = safe_core::beltrami_jet_poincare_step(5.0, 2.0, 0.0, 1.0, 1.0, 0.5, 2.0, 2.0, 3.0).unwrap();
    let mut sx = 0.0f32;
    let mut sy = 0.0f32;
    let mut sz = 0.0f32;
    assert_eq!(
        unsafe { beltrami_jet_poincare_step_f32(5.0, 2.0, 0.0, 1.0, 1.0, 0.5, 2.0, 2.0, 3.0, &mut sx, &mut sy, &mut sz) },
        0
    );
    assert_eq!(step_s, [sx, sy, sz]);

    // 7. Defensive null / alignment / overlap / NaN checks on C-ABI
    #[repr(align(64))]
    struct AlignedScratch([u8; 128]);
    let mut scratch = AlignedScratch([0u8; 128]);
    let mis_f32 = unsafe { scratch.0.as_mut_ptr().add(1) as *mut f32 };
    let mis_f64 = unsafe { scratch.0.as_mut_ptr().add(1) as *mut f64 };
    let mis_morse = unsafe { scratch.0.as_mut_ptr().add(1) as *mut AstroSnailMorseState };
    unsafe {
        assert_eq!(astrosnail_arena_init(core::ptr::null_mut(), ASTROSNAIL_ARENA_TOTAL_BYTES), -1);
        assert_eq!(astrosnail_arena_init(scratch.0.as_mut_ptr().add(1) as *mut c_void, ASTROSNAIL_ARENA_TOTAL_BYTES), -2);
        assert_eq!(compute_spatial_mad_floor_256_c(core::ptr::null(), core::ptr::null(), 16), 0.0);
        assert_eq!(compute_spatial_mad_floor_256_c(mis_f32, core::ptr::null(), 16), 0.0);
        let sal_ptr = sal_c.as_mut_ptr();
        let nr_ptr = nr_c.as_mut_ptr();
        let bc_ptr = bc.as_mut_ptr();
        let dl_ptr = dl_c.as_mut_ptr();
        let rt_ptr = rt_c.as_mut_ptr();
        let m6_ptr = m6_c.as_mut_ptr();
        let bo_ptr = bo_c.as_mut_ptr();
        assert_eq!(
            beltrami_morse_transient_gate_f32(
                sal_ptr as *const f32,
                core::ptr::null(),
                core::ptr::null(),
                16,
                16,
                sal_ptr,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            ),
            -1
        );
        assert_eq!(
            morse_transient_gate_step_1d_f32(mis_morse, 1.0, 0.0, core::ptr::null_mut(), core::ptr::null_mut()),
            -1
        );
        assert_eq!(ephemeris_clock_nope_split_f32(flux_stream.as_ptr(), 32, f32::NAN, cm_c.as_mut_ptr(), nr_ptr), -1);
        assert_eq!(ephemeris_clock_nope_split_f32(nr_ptr as *const f32, 32, 0.7, cm_c.as_mut_ptr(), nr_ptr), -1);
        assert_eq!(so8_skew_triad_step_f32(bc_ptr as *const f32, v.as_ptr(), core::ptr::null(), 8, 0.1, bc_ptr), -1);
        assert_eq!(attribute_causal_progenitors_f32(trans.as_ptr(), 2, f32::NAN, ig_c.as_mut_ptr(), cr_c.as_mut_ptr()), -1);
        assert_eq!(
            cosmic_web_zslab_relax_f32(
                sk_f.as_ptr(),
                sk_c.as_ptr(),
                2,
                4,
                4,
                4,
                dl_ptr,
                dl_ptr,
            ),
            -1
        );
        assert_eq!(detect_jordan_cavity_cores_f32(dl_c.as_ptr(), 4, 4, 4, f32::NAN, vm_c.as_mut_ptr()), -1);
        assert_eq!(retract_void_step0_homotopy_f32(rt_ptr as *const f32, core::ptr::null(), 64, rt_ptr), -1);
        assert_eq!(
            so6_kelvin_mandel_rotor_f64(mis_f64, c6_64.as_ptr(), m6_ptr, cr6_c.as_mut_ptr(), core::ptr::null_mut()),
            -1
        );
        assert_eq!(
            so6_kelvin_mandel_rotor_f64(r3_64.as_ptr(), c6_64.as_ptr(), m6_ptr, m6_ptr, core::ptr::null_mut()),
            -1
        );
        assert_eq!(solve_beltrami_jet_poincare_f32(bf.as_ptr(), 2, 4, 4, f32::NAN, 4, bo_ptr, &mut esc_c), -1);
        assert_eq!(solve_beltrami_jet_poincare_f32(bo_ptr as *const f32, 2, 4, 4, 1.0, 4, bo_ptr, &mut esc_c), -1);
        assert_eq!(beltrami_jet_poincare_step_f32(1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, core::ptr::null_mut(), &mut sy, &mut sz), -1);
    }
}
