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
//! Streaming lifting kernels for floating-point CDF 5/3 and 9/7.
//!
//! Each lifting step needs the previous sample of one phase. Stagger the
//! phases by one sample per step so every neighbor is already available.
//! This lets both directions read each input and write each output once,
//! carrying just one vector per step across blocks.

use crate::WaveletSample;
use crate::mla::fmla;
use crate::simd::{PortableX4, SimdVec, array};
use num_traits::AsPrimitive;

#[cfg(test)]
mod tests;

const ALPHA: f64 = -1.5861343420693648;
const BETA: f64 = -0.0529801185718856;
const GAMMA: f64 = 0.8829110755411875;
const DELTA: f64 = 0.4435068520511142;
const K: f64 = 1.1496043988602418;
const INV_K: f64 = 0.86986445162478079;

/// Runs all steps on `U` consecutive blocks. Each step produces a new phase
/// and delays the other phase by one lane. Forward starts with (odd, next
/// even), inverse with (approx, detail).
///
/// A step finishes for every block before the next one starts, so the chain
/// of dependent steps does not stall on arithmetic latency.
///
/// Also returns the input of the last step's delay.
#[inline(always)]
fn cascade<S: WaveletSample, V: SimdVec<S, N>, const N: usize, const L: usize, const U: usize>(
    mut y: [V; U],
    mut x: [V; U],
    carry: &mut [V; L],
    coeff: &[S; L],
) -> ([V; U], [V; U], [V; U]) {
    let mut undelayed = x;
    for (carry, &c) in carry.iter_mut().zip(coeff) {
        undelayed = x;
        let c = V::splat(c);
        for (y, x) in y.iter_mut().zip(&mut x) {
            let prev = x.delay(*carry);
            *carry = *x;
            (*y, *x) = (prev, y.mla(prev.add(*x), c));
        }
    }
    (y, x, undelayed)
}

#[inline(always)]
fn forward_blocks<
    S: WaveletSample,
    V: SimdVec<S, N>,
    const N: usize,
    const L: usize,
    const U: usize,
>(
    input: &[S],
    approx: &mut [S],
    details: &mut [S],
    state: &mut [S; L],
    coeff: [S; L],
    scale: Option<(S, S)>,
) {
    let (vectors, _) = input.as_chunks::<N>();
    let (pairs, _) = vectors.as_chunks::<2>();
    let a = approx.as_chunks_mut::<N>().0;
    let d = details.as_chunks_mut::<N>().0;
    let mut carry = array!(L, |i| V::splat(state[i]));
    let (inputs, _) = pairs.as_chunks::<U>();
    let (low, _) = a.as_chunks_mut::<U>();
    let (high, _) = d.as_chunks_mut::<U>();
    for ((src, a), d) in inputs.iter().zip(low).zip(high) {
        let phases = array!(U, |j| V::load_deinterleave(&src[j]));
        let (odd, even) = (array!(U, |j| phases[j].0), array!(U, |j| phases[j].1));
        // The final update uses both the previous and current detail.
        // Output the current one, before the one-lane delay.
        let (_, lo, hi) = cascade(odd, even, &mut carry, &coeff);
        for j in 0..U {
            let (mut lo, mut hi) = (lo[j], hi[j]);
            if let Some((k, ik)) = scale {
                lo = lo.mul(V::splat(k));
                hi = hi.mul(V::splat(ik));
            }
            lo.store(&mut a[j]);
            hi.store(&mut d[j]);
        }
    }
    *state = array!(L, |i| carry[i].last());
}

#[inline(always)]
fn inverse_blocks<
    S: WaveletSample,
    V: SimdVec<S, N>,
    const N: usize,
    const L: usize,
    const U: usize,
>(
    approx: &[S],
    details: &[S],
    output: &mut [S],
    state: &mut [S; L],
    coeff: [S; L],
    scale: Option<(S, S)>,
) {
    let (vectors, _) = output.as_chunks_mut::<N>();
    let (dst, _) = vectors.as_chunks_mut::<2>();
    let a = approx.as_chunks::<N>().0;
    let d = details.as_chunks::<N>().0;
    let mut carry = array!(L, |i| V::splat(state[i]));
    let (low, _) = a.as_chunks::<U>();
    let (high, _) = d.as_chunks::<U>();
    let (outputs, _) = dst.as_chunks_mut::<U>();
    for ((a, d), dst) in low.iter().zip(high).zip(outputs) {
        let (mut lo, mut hi) = (array!(U, |j| V::load(&a[j])), array!(U, |j| V::load(&d[j])));
        if let Some((k, ik)) = scale {
            lo = array!(U, |j| lo[j].mul(V::splat(ik)));
            hi = array!(U, |j| hi[j].mul(V::splat(k)));
        }
        let (even, odd, _) = cascade(lo, hi, &mut carry, &coeff);
        for j in 0..U {
            V::store_interleave(even[j], odd[j], &mut dst[j]);
        }
    }
    *state = array!(L, |i| carry[i].last());
}

#[inline(always)]
fn forward_interior<S: WaveletSample, V: SimdVec<S, N>, const N: usize, const L: usize>(
    input: &[S],
    approx: &mut [S],
    details: &mut [S],
    mut state: [S; L],
    coeff: [S; L],
    scale: Option<(S, S)>,
) -> [S; L] {
    let count = input.len() / 2;
    let (a, d) = (&mut approx[..count], &mut details[..count]);
    let bulk = if V::UNROLL_LIFT_FORWARD {
        forward_blocks::<S, V, N, L, 4>(input, a, d, &mut state, coeff, scale);
        count / (4 * N) * (4 * N)
    } else {
        0
    };
    forward_blocks::<S, V, N, L, 1>(
        &input[2 * bulk..],
        &mut a[bulk..],
        &mut d[bulk..],
        &mut state,
        coeff,
        scale,
    );
    let done = count / N * N;
    forward_blocks::<S, V::Scalar, 1, L, 1>(
        &input[2 * done..],
        &mut a[done..],
        &mut d[done..],
        &mut state,
        coeff,
        scale,
    );
    state
}

#[inline(always)]
fn inverse_interior<S: WaveletSample, V: SimdVec<S, N>, const N: usize, const L: usize>(
    approx: &[S],
    details: &[S],
    output: &mut [S],
    mut state: [S; L],
    coeff: [S; L],
    scale: Option<(S, S)>,
) -> [S; L] {
    let count = details.len();
    let a = &approx[..count];
    let dst = &mut output[..2 * count];
    let bulk = if V::UNROLL_LIFT_INVERSE {
        inverse_blocks::<S, V, N, L, 4>(a, details, dst, &mut state, coeff, scale);
        count / (4 * N) * (4 * N)
    } else {
        0
    };
    inverse_blocks::<S, V, N, L, 1>(
        &a[bulk..],
        &details[bulk..],
        &mut dst[2 * bulk..],
        &mut state,
        coeff,
        scale,
    );
    let done = count / N * N;
    inverse_blocks::<S, V::Scalar, 1, L, 1>(
        &a[done..],
        &details[done..],
        &mut dst[2 * done..],
        &mut state,
        coeff,
        scale,
    );
    state
}

// Interior samples follow the selected backend's multiply-add rounding.
// Mirrored endpoints retain the original target's scalar rounding, which
// can differ from the runtime-selected backend on x86.
#[inline(always)]
fn lift<S: WaveletSample, One: SimdVec<S, 1>>(y: S, l: S, r: S, c: S) -> S {
    One::splat(y).mla(One::splat(l + r), One::splat(c)).last()
}

#[inline(always)]
fn mirror<S: WaveletSample>(y: S, x: S, c: S) -> S {
    fmla(x + x, c, y)
}

#[inline(always)]
pub(crate) fn forward97<S: WaveletSample, V: SimdVec<S, N>, const N: usize>(
    src: &[S],
    a: &mut [S],
    d: &mut [S],
) where
    f64: AsPrimitive<S>,
{
    let (alpha, beta, gamma, delta) = (ALPHA.as_(), BETA.as_(), GAMMA.as_(), DELTA.as_());
    let (k, ik): (S, S) = (K.as_(), INV_K.as_());
    let step = lift::<S, V::Scalar>;

    // p, u and q are the results after the alpha, beta and gamma steps.
    let p0 = step(src[1], src[0], src[2], alpha);
    let u0 = mirror(src[0], p0, beta);
    let (e2, rest, p1) = match src[4..].split_first() {
        Some((&e2, rest)) => (e2, rest, step(src[3], src[2], e2, alpha)),
        // At the minimum length the second predict already hits the right edge.
        None => (src[2], &src[4..], mirror(src[3], src[2], alpha)),
    };
    let u1 = step(src[2], p0, p1, beta);
    let q0 = step(p0, u0, u1, gamma);
    a[0] = mirror(u0, q0, delta) * k;
    d[0] = q0 * ik;

    // Odd / next-even pairs starting at (x[5], x[6]) produce (a[1], d[1]).
    let m = d.len();
    let [e, mut p, mut u, mut q] = forward_interior::<S, V, N, 4>(
        rest,
        &mut a[1..],
        &mut d[1..],
        [e2, p1, u1, q0],
        [alpha, beta, gamma, delta],
        Some((k, ik)),
    );

    if a.len() == m {
        // Even length ends with a mirrored predict at both stages.
        if m > 2 {
            let pn = mirror(src[2 * m - 1], e, alpha);
            let un = step(e, p, pn, beta);
            let qn = step(p, u, un, gamma);
            a[m - 2] = step(u, q, qn, delta) * k;
            d[m - 2] = qn * ik;
            (p, u, q) = (pn, un, qn);
        }
        let qn = mirror(p, u, gamma);
        a[m - 1] = step(u, q, qn, delta) * k;
        d[m - 1] = qn * ik;
    } else {
        // Odd length has one extra even sample, with two mirrored updates.
        let un = mirror(e, p, beta);
        let qn = step(p, u, un, gamma);
        a[m - 1] = step(u, q, qn, delta) * k;
        d[m - 1] = qn * ik;
        a[m] = mirror(un, qn, delta) * k;
    }
}

#[inline(always)]
pub(crate) fn inverse97<S: WaveletSample, V: SimdVec<S, N>, const N: usize>(
    a: &[S],
    d: &[S],
    dst: &mut [S],
) where
    f64: AsPrimitive<S>,
{
    let (alpha, beta, gamma, delta) = (
        (-ALPHA).as_(),
        (-BETA).as_(),
        (-GAMMA).as_(),
        (-DELTA).as_(),
    );
    let (k, ik): (S, S) = (K.as_(), INV_K.as_());
    let step = lift::<S, V::Scalar>;
    let (q0, q1) = (d[0] * k, d[1] * k);
    let u0 = mirror(a[0] * ik, q0, delta);
    let u1 = step(a[1] * ik, q0, q1, delta);
    let p0 = step(q0, u0, u1, gamma);
    let e0 = mirror(u0, p0, beta);

    // Two pairs of lookahead. Each new pair completes one output pair.
    let [q, u, p, e] = inverse_interior::<S, V, N, 4>(
        &a[2..],
        &d[2..],
        dst,
        [q1, u1, p0, e0],
        [delta, gamma, beta, alpha],
        Some((k, ik)),
    );
    let m = d.len();
    let tail = &mut dst[2 * m - 4..];
    let (pn, un) = if a.len() == m {
        (mirror(q, u, gamma), u)
    } else {
        let un = mirror(a[m] * ik, q, delta);
        (step(q, u, un, gamma), un)
    };
    let en = step(u, p, pn, beta);
    tail[0] = e;
    tail[1] = step(p, e, en, alpha);
    tail[2] = en;
    if a.len() == m {
        tail[3] = mirror(pn, en, alpha);
    } else {
        let last = mirror(un, pn, beta);
        tail[3] = step(pn, en, last, alpha);
        tail[4] = last;
    }
}

#[inline(always)]
pub(crate) fn forward53<S: WaveletSample, V: SimdVec<S, N>, const N: usize>(
    src: &[S],
    a: &mut [S],
    d: &mut [S],
) where
    f64: AsPrimitive<S>,
{
    let (alpha, beta) = ((-0.5f64).as_(), 0.25f64.as_());
    let step = lift::<S, V::Scalar>;
    let p0 = step(src[1], src[0], src[2], alpha);
    d[0] = p0;
    a[0] = mirror(src[0], p0, beta);
    let m = d.len();
    let [e, p] = forward_interior::<S, V, N, 2>(
        &src[3..],
        &mut a[1..],
        &mut d[1..],
        [src[2], p0],
        [alpha, beta],
        None,
    );
    if a.len() == m {
        d[m - 1] = mirror(src[2 * m - 1], e, alpha);
        a[m - 1] = step(e, p, d[m - 1], beta);
    } else {
        a[m] = mirror(e, p, beta);
    }
}

#[inline(always)]
pub(crate) fn inverse53<S: WaveletSample, V: SimdVec<S, N>, const N: usize>(
    a: &[S],
    d: &[S],
    dst: &mut [S],
) where
    f64: AsPrimitive<S>,
{
    let (alpha, beta) = (0.5f64.as_(), (-0.25f64).as_());
    let e0 = mirror(a[0], d[0], beta);
    let [p, e] =
        inverse_interior::<S, V, N, 2>(&a[1..], &d[1..], dst, [d[0], e0], [beta, alpha], None);
    let m = d.len();
    dst[2 * m - 2] = e;
    if a.len() == m {
        dst[2 * m - 1] = mirror(p, e, alpha);
    } else {
        let last = mirror(a[m], p, beta);
        dst[2 * m - 1] = lift::<S, V::Scalar>(p, e, last, alpha);
        dst[2 * m] = last;
    }
}

type ForwardFn<T> = unsafe fn(&[T], &mut [T], &mut [T]);
type InverseFn<T> = unsafe fn(&[T], &[T], &mut [T]);

pub(crate) struct LiftKernels<T> {
    forward53: ForwardFn<T>,
    inverse53: InverseFn<T>,
    forward97: ForwardFn<T>,
    inverse97: InverseFn<T>,
}

impl<T> LiftKernels<T> {
    /// # Safety
    /// The CPU must support every target feature the kernels are compiled with.
    pub(crate) unsafe fn new(
        forward53: ForwardFn<T>,
        inverse53: InverseFn<T>,
        forward97: ForwardFn<T>,
        inverse97: InverseFn<T>,
    ) -> Self {
        Self {
            forward53,
            inverse53,
            forward97,
            inverse97,
        }
    }

    pub(crate) fn forward53(&self, src: &[T], a: &mut [T], d: &mut [T]) {
        // SAFETY: the table was built for features this CPU supports.
        unsafe { (self.forward53)(src, a, d) }
    }

    pub(crate) fn inverse53(&self, a: &[T], d: &[T], dst: &mut [T]) {
        // SAFETY: the table was built for features this CPU supports.
        unsafe { (self.inverse53)(a, d, dst) }
    }

    pub(crate) fn forward97(&self, src: &[T], a: &mut [T], d: &mut [T]) {
        // SAFETY: the table was built for features this CPU supports.
        unsafe { (self.forward97)(src, a, d) }
    }

    pub(crate) fn inverse97(&self, a: &[T], d: &[T], dst: &mut [T]) {
        // SAFETY: the table was built for features this CPU supports.
        unsafe { (self.inverse97)(a, d, dst) }
    }
}

macro_rules! define_lift_kernels {
    (unsafe $name: ident, $s: ty, $v: ty => $n: literal, [$($feature: literal),+]) => {
        crate::lifting::define_lift_kernels!(@impl [unsafe] $name, $s, $v => $n, [$($feature),+]);
    };
    ($name: ident, $s: ty, $v: ty => $n: literal) => {
        crate::lifting::define_lift_kernels!(@impl [] $name, $s, $v => $n, []);
    };
    (@impl [$($unsafe: tt)?] $name: ident, $s: ty, $v: ty => $n: literal, [$($feature: literal),*]) => {
        /// # Safety
        /// When unsafe, the CPU must support the kernels' target features.
        pub(crate) $($unsafe)? fn $name() -> crate::lifting::LiftKernels<$s> {
            use crate::lifting as l;

            $(#[target_feature(enable = $feature)])*
            fn forward53(src: &[$s], a: &mut [$s], d: &mut [$s]) {
                l::forward53::<$s, $v, $n>(src, a, d)
            }
            $(#[target_feature(enable = $feature)])*
            fn inverse53(a: &[$s], d: &[$s], dst: &mut [$s]) {
                l::inverse53::<$s, $v, $n>(a, d, dst)
            }
            $(#[target_feature(enable = $feature)])*
            fn forward97(src: &[$s], a: &mut [$s], d: &mut [$s]) {
                l::forward97::<$s, $v, $n>(src, a, d)
            }
            $(#[target_feature(enable = $feature)])*
            fn inverse97(a: &[$s], d: &[$s], dst: &mut [$s]) {
                l::inverse97::<$s, $v, $n>(a, d, dst)
            }

            // SAFETY: forwarded to the caller when the kernels need target features.
            unsafe { l::LiftKernels::new(forward53, inverse53, forward97, inverse97) }
        }
    };
}

#[allow(unused_imports)]
pub(crate) use define_lift_kernels;

define_lift_kernels!(portable_lift_f32, f32, PortableX4<f32> => 4);
define_lift_kernels!(portable_lift_f64, f64, PortableX4<f64> => 4);

pub(crate) trait LiftKernelsProvider: Sized {
    fn lift_kernels() -> LiftKernels<Self>;
}

macro_rules! provide_lift_kernels {
    ($s: ty, $neon: ident, $avx: ident, $sse: ident, $wasm: ident, $portable: ident) => {
        impl LiftKernelsProvider for $s {
            fn lift_kernels() -> LiftKernels<$s> {
                #[cfg(all(target_arch = "aarch64", feature = "neon"))]
                {
                    return crate::neon::$neon();
                }
                #[cfg(all(target_arch = "x86_64", feature = "avx"))]
                {
                    if crate::factory::has_valid_avx() {
                        // SAFETY: AVX2 and FMA were detected just above.
                        return unsafe { crate::avx::$avx() };
                    }
                }
                #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), feature = "sse"))]
                {
                    if crate::factory::has_valid_sse() {
                        // SAFETY: SSE4.1 was detected just above.
                        return unsafe { crate::sse::$sse() };
                    }
                }
                #[cfg(all(target_arch = "wasm32", feature = "wasm"))]
                {
                    // SAFETY: wasm has no runtime detection, a module built
                    // with simd128 kernels requires a SIMD capable engine.
                    return unsafe { crate::wasm::$wasm() };
                }
                #[allow(unreachable_code)]
                $portable()
            }
        }
    };
}

provide_lift_kernels!(
    f32,
    neon_lift_f32,
    avx_lift_f32,
    sse_lift_f32,
    wasm_lift_f32,
    portable_lift_f32
);
provide_lift_kernels!(
    f64,
    neon_lift_f64,
    avx_lift_f64,
    sse_lift_f64,
    wasm_lift_f64,
    portable_lift_f64
);
