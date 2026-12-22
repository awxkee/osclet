/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
//! NEON backend.
//!
//! NEON is part of the aarch64 baseline, so the kernels need no runtime
//! detection. Intrinsics still have to be called in `unsafe` blocks from the
//! trait methods (which cannot carry `#[target_feature]`); they are sound
//! because NEON is always available and every load/store gets a whole array.
use crate::lifting::define_lift_kernels;
use crate::poly::{InterleavedPhases, SplitSink, Tap, define_poly_kernels};
use crate::simd::{ScalarFma, SimdVec};
use std::arch::aarch64::*;

#[inline(always)]
fn ld4(src: &[f32; 4]) -> float32x4_t {
    // SAFETY: reads exactly the four items of `src`.
    unsafe { vld1q_f32(src.as_ptr()) }
}

#[inline(always)]
fn st4(dst: &mut [f32; 4], v: float32x4_t) {
    // SAFETY: writes exactly the four items of `dst`.
    unsafe { vst1q_f32(dst.as_mut_ptr(), v) }
}

#[inline(always)]
fn ld2(src: &[f64; 2]) -> float64x2_t {
    // SAFETY: reads exactly the two items of `src`.
    unsafe { vld1q_f64(src.as_ptr()) }
}

#[inline(always)]
fn st2(dst: &mut [f64; 2], v: float64x2_t) {
    // SAFETY: writes exactly the two items of `dst`.
    unsafe { vst1q_f64(dst.as_mut_ptr(), v) }
}

#[derive(Copy, Clone)]
#[repr(transparent)]
pub(crate) struct NeonF32(float32x4_t);

impl SimdVec<f32, 4> for NeonF32 {
    const UNROLL: usize = 4;
    const UNROLL_FOUR_TAP_AND_DYNAMIC: bool = true;
    const FIXED_TWENTY_TAPS: bool = true;
    const UNROLL_LIFT_FORWARD: bool = true;
    const UNROLL_LIFT_INVERSE: bool = true;
    type Scalar = ScalarFma<f32>;

    #[inline(always)]
    fn splat(v: f32) -> Self {
        Self(unsafe { vdupq_n_f32(v) })
    }
    #[inline(always)]
    fn load(src: &[f32; 4]) -> Self {
        Self(ld4(src))
    }
    #[inline(always)]
    fn store(self, dst: &mut [f32; 4]) {
        st4(dst, self.0)
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Self(unsafe { vaddq_f32(self.0, b.0) })
    }
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        Self(unsafe { vmulq_f32(self.0, b.0) })
    }
    #[inline(always)]
    fn mla(self, a: Self, b: Self) -> Self {
        Self(unsafe { vfmaq_f32(self.0, a.0, b.0) })
    }
    #[inline(always)]
    fn load_deinterleave(src: &[[f32; 4]; 2]) -> (Self, Self) {
        // SAFETY: reads exactly the eight items of `src`.
        let v = unsafe { vld2q_f32(src.as_flattened().as_ptr()) };
        (Self(v.0), Self(v.1))
    }
    #[inline(always)]
    fn store_interleave(a: Self, b: Self, dst: &mut [[f32; 4]; 2]) {
        // SAFETY: writes exactly the eight items of `dst`.
        unsafe { vst2q_f32(dst.as_flattened_mut().as_mut_ptr(), float32x4x2_t(a.0, b.0)) }
    }

    #[inline(always)]
    fn prep_coeffs<const H: usize>(c: &[f32; H]) -> [Self; H] {
        // four coefficients per register, consumed by lane indexed FMA;
        // only the first `H.div_ceil(4)` entries are used
        std::array::from_fn(|j| {
            Self(ld4(&std::array::from_fn(|l| {
                c.get(4 * j + l).copied().unwrap_or_default()
            })))
        })
    }
    #[inline(always)]
    fn mla_k<const H: usize>(self, a: Self, c: &[Self; H], k: usize) -> Self {
        let v = c[k / 4].0;
        Self(unsafe {
            match k % 4 {
                0 => vfmaq_laneq_f32::<0>(self.0, a.0, v),
                1 => vfmaq_laneq_f32::<1>(self.0, a.0, v),
                2 => vfmaq_laneq_f32::<2>(self.0, a.0, v),
                _ => vfmaq_laneq_f32::<3>(self.0, a.0, v),
            }
        })
    }
    #[inline(always)]
    fn mul_k<const H: usize>(a: Self, c: &[Self; H], k: usize) -> Self {
        let v = c[k / 4].0;
        Self(unsafe {
            match k % 4 {
                0 => vmulq_laneq_f32::<0>(a.0, v),
                1 => vmulq_laneq_f32::<1>(a.0, v),
                2 => vmulq_laneq_f32::<2>(a.0, v),
                _ => vmulq_laneq_f32::<3>(a.0, v),
            }
        })
    }
}

#[derive(Copy, Clone)]
#[repr(transparent)]
pub(crate) struct NeonF64(float64x2_t);

impl SimdVec<f64, 2> for NeonF64 {
    const UNROLL_FOUR_TAP_AND_DYNAMIC: bool = true;
    const FIXED_TWENTY_TAPS: bool = true;
    const UNROLL_LIFT_FORWARD: bool = true;
    const UNROLL_LIFT_INVERSE: bool = true;
    type Scalar = ScalarFma<f64>;

    #[inline(always)]
    fn splat(v: f64) -> Self {
        Self(unsafe { vdupq_n_f64(v) })
    }
    #[inline(always)]
    fn load(src: &[f64; 2]) -> Self {
        Self(ld2(src))
    }
    #[inline(always)]
    fn store(self, dst: &mut [f64; 2]) {
        st2(dst, self.0)
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Self(unsafe { vaddq_f64(self.0, b.0) })
    }
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        Self(unsafe { vmulq_f64(self.0, b.0) })
    }
    #[inline(always)]
    fn mla(self, a: Self, b: Self) -> Self {
        Self(unsafe { vfmaq_f64(self.0, a.0, b.0) })
    }
    #[inline(always)]
    fn load_deinterleave(src: &[[f64; 2]; 2]) -> (Self, Self) {
        // two plain loads + uzp beat LD2 for 64-bit lanes
        let (a, b) = (ld2(&src[0]), ld2(&src[1]));
        unsafe { (Self(vuzp1q_f64(a, b)), Self(vuzp2q_f64(a, b))) }
    }
    #[inline(always)]
    fn store_interleave(a: Self, b: Self, dst: &mut [[f64; 2]; 2]) {
        // SAFETY: writes exactly the four items of `dst`.
        unsafe { vst2q_f64(dst.as_flattened_mut().as_mut_ptr(), float64x2x2_t(a.0, b.0)) }
    }

    #[inline(always)]
    fn prep_coeffs<const H: usize>(c: &[f64; H]) -> [Self; H] {
        // two coefficients per register, consumed by lane indexed FMA;
        // only the first `H.div_ceil(2)` entries are used
        std::array::from_fn(|j| {
            Self(ld2(&std::array::from_fn(|l| {
                c.get(2 * j + l).copied().unwrap_or_default()
            })))
        })
    }
    #[inline(always)]
    fn mla_k<const H: usize>(self, a: Self, c: &[Self; H], k: usize) -> Self {
        let v = c[k / 2].0;
        Self(unsafe {
            match k % 2 {
                0 => vfmaq_laneq_f64::<0>(self.0, a.0, v),
                _ => vfmaq_laneq_f64::<1>(self.0, a.0, v),
            }
        })
    }
    #[inline(always)]
    fn mul_k<const H: usize>(a: Self, c: &[Self; H], k: usize) -> Self {
        let v = c[k / 2].0;
        Self(unsafe {
            match k % 2 {
                0 => vmulq_laneq_f64::<0>(a.0, v),
                _ => vmulq_laneq_f64::<1>(a.0, v),
            }
        })
    }
}

define_poly_kernels!(neon_poly_kernels_f32_vertical, f32, NeonF32 => 4);
define_poly_kernels!(neon_poly_kernels_f64_vertical, f64, NeonF64 => 2);

pub(crate) fn neon_poly_kernels_f32() -> crate::poly::PolyKernels<f32> {
    // SAFETY: NEON is part of the aarch64 baseline.
    unsafe { neon_poly_kernels_f32_vertical().with_analyze_interleaved(analyze_interleaved_f32) }
}

pub(crate) fn neon_poly_kernels_f64() -> crate::poly::PolyKernels<f64> {
    // SAFETY: NEON is part of the aarch64 baseline.
    unsafe { neon_poly_kernels_f64_vertical().with_analyze_interleaved(analyze_interleaved_f64) }
}

/// Forward rows straight from the interleaved signal for 2-lane f64.
///
/// With two lanes a sample pair `(x[2k], x[2k + 1])` lines up with a
/// coefficient pair `(lp[2t], lp[2t + 1])`, so multiplying whole pairs and
/// finishing with a pairwise add avoids the per-tap deinterleave that the
/// vertical kernel pays for. Each iteration produces `OUT` outputs.
#[target_feature(enable = "neon")]
#[inline]
fn analyze_pairs<const H: usize, const OUT: usize>(
    pairs: &[[f64; 2]],
    taps: &[Tap<f64>; H],
    approx: &mut [f64],
    details: &mut [f64],
) {
    let lp: [float64x2_t; H] = std::array::from_fn(|t| ld2(&[taps[t][0], taps[t][1]]));
    let hp: [float64x2_t; H] = std::array::from_fn(|t| ld2(&[taps[t][2], taps[t][3]]));
    let (u_blocks, u_tail) = approx.as_chunks_mut::<OUT>();
    let (v_blocks, v_tail) = details.as_chunks_mut::<OUT>();
    let blocks = u_blocks.iter_mut().zip(v_blocks.iter_mut());
    for (j, (u, v)) in blocks.enumerate() {
        let w = &pairs[j * OUT..][..OUT + H - 1];
        let mut a: [float64x2_t; OUT] = std::array::from_fn(|o| vmulq_f64(ld2(&w[o]), lp[0]));
        let mut d: [float64x2_t; OUT] = std::array::from_fn(|o| vmulq_f64(ld2(&w[o]), hp[0]));
        for t in 1..H {
            for o in 0..OUT {
                let x = ld2(&w[o + t]);
                a[o] = vfmaq_f64(a[o], x, lp[t]);
                d[o] = vfmaq_f64(d[o], x, hp[t]);
            }
        }
        let (u, _) = u.as_chunks_mut::<2>();
        let (v, _) = v.as_chunks_mut::<2>();
        // Group stores by output so each band is written contiguously.
        for (o, u) in u.iter_mut().enumerate() {
            st2(u, vpaddq_f64(a[2 * o], a[2 * o + 1]));
        }
        for (o, v) in v.iter_mut().enumerate() {
            st2(v, vpaddq_f64(d[2 * o], d[2 * o + 1]));
        }
    }
    let done = u_blocks.len() * OUT;
    for (i, (u, v)) in u_tail.iter_mut().zip(v_tail.iter_mut()).enumerate() {
        let w = &pairs[done + i..][..H];
        let mut a = vmulq_f64(ld2(&w[0]), lp[0]);
        let mut d = vmulq_f64(ld2(&w[0]), hp[0]);
        for t in 1..H {
            a = vfmaq_f64(a, ld2(&w[t]), lp[t]);
            d = vfmaq_f64(d, ld2(&w[t]), hp[t]);
        }
        *u = vaddvq_f64(a);
        *v = vaddvq_f64(d);
    }
}

#[target_feature(enable = "neon")]
fn analyze_interleaved_f64(x: &[f64], taps: &[Tap<f64>], approx: &mut [f64], details: &mut [f64]) {
    assert_eq!(approx.len(), details.len());
    let (pairs, _) = x.as_chunks::<2>();
    macro_rules! fixed {
        ($h: literal, $out: literal) => {
            analyze_pairs::<$h, $out>(pairs, taps.try_into().unwrap(), approx, details)
        };
    }
    match taps.len() {
        // With no subsequent taps the two-tap filter can finish 16
        // pairs together, writing 128 consecutive bytes per band.
        1 => fixed!(1, 16),
        2 => fixed!(2, 8),
        3 => fixed!(3, 8),
        4 => fixed!(4, 8),
        5 => fixed!(5, 4),
        6 => fixed!(6, 4),
        8 => fixed!(8, 4),
        10 => fixed!(10, 4),
        _ => paired_rows::<f64, NeonF64, 2>(x, taps, approx, details),
    }
}

/// Process interleaved even and odd samples, preserving the separate accumulators
/// for both phases until a horizontal pairwise add at the end.
trait PairVector<S: Copy, const N: usize>: SimdVec<S, N> {
    fn coeffs(tap: &Tap<S>) -> (Self, Self);
    fn pair_add(self, other: Self) -> Self;
}

impl PairVector<f32, 4> for NeonF32 {
    #[inline(always)]
    fn coeffs(tap: &Tap<f32>) -> (Self, Self) {
        // Each vector consumes two pairs, so duplicate both tap halves.
        unsafe {
            let t = ld4(tap);
            let (lo, hi) = (vget_low_f32(t), vget_high_f32(t));
            (Self(vcombine_f32(lo, lo)), Self(vcombine_f32(hi, hi)))
        }
    }
    #[inline(always)]
    fn pair_add(self, other: Self) -> Self {
        Self(unsafe { vpaddq_f32(self.0, other.0) })
    }
}

impl PairVector<f64, 2> for NeonF64 {
    #[inline(always)]
    fn coeffs(tap: &Tap<f64>) -> (Self, Self) {
        (Self(ld2(&[tap[0], tap[1]])), Self(ld2(&[tap[2], tap[3]])))
    }
    #[inline(always)]
    fn pair_add(self, other: Self) -> Self {
        Self(unsafe { vpaddq_f64(self.0, other.0) })
    }
}

#[inline(always)]
fn paired_rows<S: Copy, V: PairVector<S, N>, const N: usize>(
    x: &[S],
    taps: &[Tap<S>],
    approx: &mut [S],
    details: &mut [S],
) {
    assert_eq!(approx.len(), details.len());
    let (first, rest) = taps.split_first().unwrap();
    let (lo, hi) = V::coeffs(first);
    // Each vector holds N/2 input pairs. Two accumulators produce one
    // vector of outputs. One tap advances the source by a single pair.
    const U: usize = 8;
    let width = U * N / 2;
    let end = approx.len() / width * width;
    let (a, a_tail) = approx.split_at_mut(end);
    let (d, d_tail) = details.split_at_mut(end);
    for (j, (a, d)) in a
        .chunks_exact_mut(width)
        .zip(d.chunks_exact_mut(width))
        .enumerate()
    {
        let w = &x[j * U * N..][..U * N + 2 * rest.len()];
        let row = w[..U * N].as_chunks::<N>().0;
        let mut u: [V; U] = std::array::from_fn(|b| V::load(&row[b]).mul(lo));
        let mut v: [V; U] = std::array::from_fn(|b| V::load(&row[b]).mul(hi));
        for (s, tap) in rest.iter().enumerate() {
            let (lo, hi) = V::coeffs(tap);
            let row = w[2 * (s + 1)..][..U * N].as_chunks::<N>().0;
            for b in 0..U {
                let pair = V::load(&row[b]);
                u[b] = u[b].mla(pair, lo);
                v[b] = v[b].mla(pair, hi);
            }
        }
        for (b, (a, d)) in a
            .as_chunks_mut::<N>()
            .0
            .iter_mut()
            .zip(d.as_chunks_mut::<N>().0)
            .enumerate()
        {
            u[2 * b].pair_add(u[2 * b + 1]).store(a);
            v[2 * b].pair_add(v[2 * b + 1]).store(d);
        }
    }
    if !a_tail.is_empty() {
        crate::poly::poly_rows_dyn::<S, V, N, _, _>(
            InterleavedPhases(&x[2 * end..]),
            taps,
            SplitSink::new(a_tail, d_tail),
        );
    }
}

/// Process two- and four-tap filters in groups of 16 output pairs. Each
/// tap already stores its low and high coefficients in one NEON vector.
#[inline(always)]
fn short_rows_f32<const H: usize>(
    x: &[f32],
    taps: &[Tap<f32>; H],
    approx: &mut [f32],
    details: &mut [f32],
) {
    debug_assert!(H == 1 || H == 2);
    assert_eq!(approx.len(), details.len());
    let (a_blocks, a_tail) = approx.as_chunks_mut::<16>();
    let (d_blocks, d_tail) = details.as_chunks_mut::<16>();
    let first = NeonF32::prep_coeffs(&taps[0]);
    let last = NeonF32::prep_coeffs(&taps[H - 1]);
    for (j, (a, d)) in a_blocks.iter_mut().zip(d_blocks).enumerate() {
        let w = &x[j * 32..][..32 + 2 * (H - 1)];
        let load = |offset: usize| {
            let pair = w[offset..].as_chunks::<4>().0.first_chunk::<2>().unwrap();
            NeonF32::load_deinterleave(pair)
        };
        let rows: [_; 4] = std::array::from_fn(|b| load(b * 8));
        let a = a.as_chunks_mut::<4>().0;
        let d = d.as_chunks_mut::<4>().0;
        let results: [_; 4] = std::array::from_fn(|b| {
            let (p, q) = rows[b];
            let mut u = NeonF32::mul_k(p, &first, 0).mla_k(q, &first, 1);
            let mut v = NeonF32::mul_k(p, &first, 2).mla_k(q, &first, 3);
            if H == 2 {
                // Each second window is shifted by one pair. Take the
                // next lane from the adjacent block where available.
                let (p1, q1) = if b < 3 {
                    let (r, s) = rows[b + 1];
                    unsafe {
                        (
                            NeonF32(vextq_f32::<1>(p.0, r.0)),
                            NeonF32(vextq_f32::<1>(q.0, s.0)),
                        )
                    }
                } else {
                    // Load exactly the last four pairs, including the overlap.
                    load(3 * 8 + 2)
                };
                u = u.mla_k(p1, &last, 0).mla_k(q1, &last, 1);
                v = v.mla_k(p1, &last, 2).mla_k(q1, &last, 3);
            }
            (u, v)
        });
        // As in the f64 kernel, finish one band before storing the other.
        for b in 0..4 {
            results[b].0.store(&mut a[b]);
        }
        for b in 0..4 {
            results[b].1.store(&mut d[b]);
        }
    }
    if !a_tail.is_empty() {
        crate::poly::poly_rows::<f32, NeonF32, 4, H, _, _>(
            InterleavedPhases(&x[a_blocks.len() * 32..]),
            taps,
            SplitSink::new(a_tail, d_tail),
        );
    }
}

fn analyze_interleaved_f32(x: &[f32], taps: &[Tap<f32>], a: &mut [f32], d: &mut [f32]) {
    // The first two lengths use a single chain. Keep their accumulation
    // order, including the scalar tail, identical to split-phase analysis.
    match taps.len() {
        1 => short_rows_f32::<1>(x, taps.try_into().unwrap(), a, d),
        2 => short_rows_f32::<2>(x, taps.try_into().unwrap(), a, d),
        _ => paired_rows::<f32, NeonF32, 4>(x, taps, a, d),
    }
}

define_lift_kernels!(neon_lift_f32, f32, NeonF32 => 4);
define_lift_kernels!(neon_lift_f64, f64, NeonF64 => 2);
