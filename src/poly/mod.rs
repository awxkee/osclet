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
//! Polyphase formulation of the filter-bank DWT.
//!
//! For an `L = 2H` taps orthogonal/biorthogonal filter the single level
//! transform used by this crate is
//!
//! ```text
//! a[i] = Σ_j lp[j] · x̃[2i - (L - 2) + j]      d[i] = Σ_j hp[j] · x̃[2i - (L - 2) + j]
//! ```
//!
//! where `x̃` is the border-extended signal. Splitting `x̃` into its even
//! (`E[k] = x̃[2k - (L - 2)]`) and odd (`O[k] = x̃[2k - (L - 2) + 1]`) phases turns
//! both outputs into plain `H`-tap FIR filters over contiguous memory:
//!
//! ```text
//! a[i] = Σ_t lp[2t]·E[i+t] + lp[2t+1]·O[i+t]
//! ```
//!
//! The synthesis side has the very same shape: every reconstructed even/odd
//! sample is an `H`-tap filter over `approx` and `details`, and for the output
//! length `2·len - L + 2` *no* term ever falls outside the coefficient arrays,
//! so the inverse has no boundary handling at all and fully overwrites the
//! destination.
//!
//! Split-phase analysis and synthesis share a vector kernel. A backend
//! can specialize analysis directly on interleaved input.
use crate::border_mode::BorderMode;
use crate::err::{OscletError, try_vec};
use crate::simd::{PortableScalar, PortableX4, SimdVec, array};
use crate::util::{dwt_length, idwt_length, low_pass_to_high};
use crate::{
    DwtForwardExecutor, DwtInverseExecutor, DwtSize, IncompleteDwtExecutor, WaveletSample,
};
use num_traits::AsPrimitive;

/// The four polyphase filters of one tap:
/// `u += t[0]·p + t[1]·q` and `v += t[2]·p + t[3]·q`.
pub(crate) type Tap<S> = [S; 4];

/// The two polyphase components `p` (even) and `q` (odd) a kernel reads.
pub(crate) trait Phases<S: Copy>: Copy {
    /// Phase samples `k..k + len`.
    fn window(self, k: usize, len: usize) -> Self;
    /// Drops the first `k` phase samples.
    fn skip(self, k: usize) -> Self;
    /// `N` consecutive samples of both phases starting at phase sample `k`.
    fn load<V: SimdVec<S, N>, const N: usize>(self, k: usize) -> (V, V);
}

/// Phases stored in two separate arrays.
#[derive(Copy, Clone)]
pub(crate) struct SplitPhases<'a, S> {
    pub(crate) even: &'a [S],
    pub(crate) odd: &'a [S],
}

impl<S: Copy> Phases<S> for SplitPhases<'_, S> {
    #[inline(always)]
    fn window(self, k: usize, len: usize) -> Self {
        Self {
            even: &self.even[k..k + len],
            odd: &self.odd[k..k + len],
        }
    }
    #[inline(always)]
    fn skip(self, k: usize) -> Self {
        Self {
            even: &self.even[k..],
            odd: &self.odd[k..],
        }
    }
    #[inline(always)]
    fn load<V: SimdVec<S, N>, const N: usize>(self, k: usize) -> (V, V) {
        (
            V::load(lanes(&self.even[k..])),
            V::load(lanes(&self.odd[k..])),
        )
    }
}

/// Both phases interleaved in one signal: `x[2k]` is even, `x[2k + 1]` odd.
#[derive(Copy, Clone)]
pub(crate) struct InterleavedPhases<'a, S>(pub(crate) &'a [S]);

impl<S: Copy> Phases<S> for InterleavedPhases<'_, S> {
    #[inline(always)]
    fn window(self, k: usize, len: usize) -> Self {
        Self(&self.0[2 * k..2 * (k + len)])
    }
    #[inline(always)]
    fn skip(self, k: usize) -> Self {
        Self(&self.0[2 * k..])
    }
    #[inline(always)]
    fn load<V: SimdVec<S, N>, const N: usize>(self, k: usize) -> (V, V) {
        let pair = self.0[2 * k..].as_chunks::<N>().0.first_chunk::<2>();
        V::load_deinterleave(pair.expect("phase window too short"))
    }
}

#[inline(always)]
fn lanes<S, const N: usize>(s: &[S]) -> &[S; N] {
    s.first_chunk().expect("phase window too short")
}

/// Where a kernel writes its two outputs, front to back.
pub(crate) trait Sink<S: Copy> {
    /// Outputs still to be written.
    fn remaining(&self) -> usize;
    /// Writes the next `N` outputs of both filters.
    fn push<V: SimdVec<S, N>, const N: usize>(&mut self, u: V, v: V);
}

/// Separate outputs, `u` and `v` have equal length.
pub(crate) struct SplitSink<'a, S> {
    pub(crate) u: &'a mut [S],
    pub(crate) v: &'a mut [S],
}

impl<'a, S> SplitSink<'a, S> {
    pub(crate) fn new(u: &'a mut [S], v: &'a mut [S]) -> Self {
        assert_eq!(u.len(), v.len());
        Self { u, v }
    }
}

impl<S: Copy> Sink<S> for SplitSink<'_, S> {
    #[inline(always)]
    fn remaining(&self) -> usize {
        self.u.len()
    }
    #[inline(always)]
    fn push<V: SimdVec<S, N>, const N: usize>(&mut self, u: V, v: V) {
        let (u_head, u_rest) = std::mem::take(&mut self.u)
            .split_first_chunk_mut::<N>()
            .expect("output exhausted");
        let (v_head, v_rest) = std::mem::take(&mut self.v)
            .split_first_chunk_mut::<N>()
            .expect("output exhausted");
        u.store(u_head);
        v.store(v_head);
        self.u = u_rest;
        self.v = v_rest;
    }
}

/// One output receiving `[u0, v0, u1, v1, ...]`.
pub(crate) struct InterleavedSink<'a, S>(pub(crate) &'a mut [S]);

impl<S: Copy> Sink<S> for InterleavedSink<'_, S> {
    #[inline(always)]
    fn remaining(&self) -> usize {
        self.0.len() / 2
    }
    #[inline(always)]
    fn push<V: SimdVec<S, N>, const N: usize>(&mut self, u: V, v: V) {
        let (head, rest) = std::mem::take(&mut self.0).split_at_mut(2 * N);
        let head = head.as_chunks_mut::<N>().0.first_chunk_mut::<2>();
        V::store_interleave(u, v, head.expect("output exhausted"));
        self.0 = rest;
    }
}

/// Computes `U` consecutive blocks of `N` outputs of both filters.
trait Filter<S: Copy, V: SimdVec<S, N>, const N: usize> {
    /// Phase samples one block of `N` outputs depends on.
    fn window(&self) -> usize;
    /// `w` holds the `(U - 1) * N + window()` phase samples of the blocks.
    ///
    /// The blocks are computed tap by tap (register blocking): every tap
    /// loads `U` phase vectors and reuses its coefficients across them.
    fn apply<P: Phases<S>, const U: usize>(&self, w: P) -> [(V, V); U];
}

/// Filter with a compile-time number of taps, coefficients held in registers.
struct FixedFilter<V, const H: usize>([[V; H]; 4]);

impl<V, const H: usize> FixedFilter<V, H> {
    #[inline(always)]
    fn new<S: Copy, const N: usize>(taps: &[Tap<S>; H]) -> Self
    where
        V: SimdVec<S, N>,
    {
        let coeffs = array!(4, |f| V::prep_coeffs(&array!(H, |s| taps[s][f])));
        // Opaque to the optimizer: otherwise LLVM may see through the packed
        // lanes and keep one register per coefficient, spilling in the loop.
        if N == 1 {
            return Self(coeffs);
        }
        Self(std::hint::black_box(coeffs))
    }
}

impl<S: Copy, V: SimdVec<S, N>, const N: usize, const H: usize> Filter<S, V, N>
    for FixedFilter<V, H>
{
    #[inline(always)]
    fn window(&self) -> usize {
        N + H - 1
    }

    #[inline(always)]
    fn apply<P: Phases<S>, const U: usize>(&self, w: P) -> [(V, V); U] {
        array!(U, |b| self.block::<S, N, P>(w, b * N))
    }
}

impl<V, const H: usize> FixedFilter<V, H> {
    /// One block of `N` outputs whose phases start at `k`.
    #[inline(always)]
    fn block<S: Copy, const N: usize, P: Phases<S>>(&self, w: P, k: usize) -> (V, V)
    where
        V: SimdVec<S, N>,
    {
        let c = &self.0;
        let (p0, q0) = w.load::<V, N>(k);
        if H <= 2 {
            // short filters: a single chain per output is cheaper than
            // combining split accumulators
            let mut u = V::mul_k(p0, &c[0], 0).mla_k(q0, &c[1], 0);
            let mut v = V::mul_k(p0, &c[2], 0).mla_k(q0, &c[3], 0);
            for s in 1..H {
                let (p, q) = w.load::<V, N>(k + s);
                u = u.mla_k(p, &c[0], s).mla_k(q, &c[1], s);
                v = v.mla_k(p, &c[2], s).mla_k(q, &c[3], s);
            }
            return (u, v);
        }
        // the `p` and `q` contributions accumulate separately, halving the
        // dependency chain length
        let mut up = V::mul_k(p0, &c[0], 0);
        let mut uq = V::mul_k(q0, &c[1], 0);
        let mut vp = V::mul_k(p0, &c[2], 0);
        let mut vq = V::mul_k(q0, &c[3], 0);
        for s in 1..H {
            let (p, q) = w.load::<V, N>(k + s);
            up = up.mla_k(p, &c[0], s);
            uq = uq.mla_k(q, &c[1], s);
            vp = vp.mla_k(p, &c[2], s);
            vq = vq.mla_k(q, &c[3], s);
        }
        (up.add(uq), vp.add(vq))
    }
}

/// Filter with a runtime number of taps.
struct DynFilter<'a, S>(&'a [Tap<S>]);

impl<S: Copy, V: SimdVec<S, N>, const N: usize> Filter<S, V, N> for DynFilter<'_, S> {
    #[inline(always)]
    fn window(&self) -> usize {
        N + self.0.len() - 1
    }

    #[inline(always)]
    fn apply<P: Phases<S>, const U: usize>(&self, w: P) -> [(V, V); U] {
        let ([c0, c1, c2, c3], rest) = self.0.split_first().expect("filter has no taps");
        let first: [(V, V); U] = array!(U, |b| w.load::<V, N>(b * N));
        let mut up: [V; U] = array!(U, |b| first[b].0.mul(V::splat(*c0)));
        let mut uq: [V; U] = array!(U, |b| first[b].1.mul(V::splat(*c1)));
        let mut vp: [V; U] = array!(U, |b| first[b].0.mul(V::splat(*c2)));
        let mut vq: [V; U] = array!(U, |b| first[b].1.mul(V::splat(*c3)));
        if U == 4 {
            // NEON can load all coefficients of a tap in one or two
            // registers and check one window for all four blocks.
            for (s, tap) in rest.iter().enumerate() {
                let c = V::prep_coeffs(tap);
                let row = w.window(s + 1, U * N);
                for b in 0..U {
                    let (p, q) = row.load::<V, N>(b * N);
                    up[b] = up[b].mla_k(p, &c, 0);
                    uq[b] = uq[b].mla_k(q, &c, 1);
                    vp[b] = vp[b].mla_k(p, &c, 2);
                    vq[b] = vq[b].mla_k(q, &c, 3);
                }
            }
        } else {
            for (s, &[c0, c1, c2, c3]) in rest.iter().enumerate() {
                let [c0, c1, c2, c3] = [V::splat(c0), V::splat(c1), V::splat(c2), V::splat(c3)];
                for b in 0..U {
                    let (p, q) = w.load::<V, N>(b * N + s + 1);
                    up[b] = up[b].mla(p, c0);
                    uq[b] = uq[b].mla(q, c1);
                    vp[b] = vp[b].mla(p, c2);
                    vq[b] = vq[b].mla(q, c3);
                }
            }
        }
        array!(U, |b| (up[b].add(uq[b]), vp[b].add(vq[b])))
    }
}

/// Emits blocks of `U × N` outputs while that many are left and returns the
/// advanced cursors (taken by value so they stay in registers).
#[inline(always)]
fn run<S, V, const N: usize, const U: usize, F, P, O>(filter: &F, mut src: P, mut out: O) -> (P, O)
where
    S: Copy,
    V: SimdVec<S, N>,
    F: Filter<S, V, N>,
    P: Phases<S>,
    O: Sink<S>,
{
    let window = (U - 1) * N + filter.window();
    while out.remaining() >= U * N {
        // a single bounds check per iteration: all loads below are at
        // constant offsets of this constant length window
        let blocks = filter.apply::<P, U>(src.window(0, window));
        for &(u, v) in &blocks {
            out.push::<V, N>(u, v);
        }
        src = src.skip(U * N);
    }
    (src, out)
}

/// Filters every remaining output of `out`:
/// `u[i] = Σ_s t[s][0]·p[i+s] + t[s][1]·q[i+s]`,
/// `v[i] = Σ_s t[s][2]·p[i+s] + t[s][3]·q[i+s]`.
///
/// The phases must hold `outputs + H - 1` samples.
#[inline(always)]
pub(crate) fn poly_rows<S, V, const N: usize, const H: usize, P, O>(
    src: P,
    taps: &[Tap<S>; H],
    out: O,
) where
    S: Copy,
    V: SimdVec<S, N>,
    P: Phases<S>,
    O: Sink<S>,
{
    let (mut src, mut out) = (src, out);
    // border calls often have fewer outputs than one vector
    if N > 1 && out.remaining() >= N {
        let filter = FixedFilter::<V, H>::new::<S, N>(taps);
        if V::UNROLL >= 4 || (V::UNROLL_FOUR_TAP_AND_DYNAMIC && H == 2) {
            (src, out) = run::<S, V, N, 4, _, _, _>(&filter, src, out);
        }
        (src, out) = run::<S, V, N, 2, _, _, _>(&filter, src, out);
        (src, out) = run::<S, V, N, 1, _, _, _>(&filter, src, out);
    }
    let filter = FixedFilter::<V::Scalar, H>::new::<S, 1>(taps);
    run::<S, V::Scalar, 1, 1, _, _, _>(&filter, src, out);
}

/// Runtime filter length version of [`poly_rows`].
#[inline(always)]
pub(crate) fn poly_rows_dyn<S, V, const N: usize, P, O>(src: P, taps: &[Tap<S>], out: O)
where
    S: Copy,
    V: SimdVec<S, N>,
    P: Phases<S>,
    O: Sink<S>,
{
    let filter = DynFilter(taps);
    let (mut src, mut out) = (src, out);
    if N > 1 && out.remaining() >= N {
        if V::UNROLL_FOUR_TAP_AND_DYNAMIC {
            (src, out) = run::<S, V, N, 4, _, _, _>(&filter, src, out);
        }
        (src, out) = run::<S, V, N, 2, _, _, _>(&filter, src, out);
        (src, out) = run::<S, V, N, 1, _, _, _>(&filter, src, out);
    }
    run::<S, V::Scalar, 1, 1, _, _, _>(&filter, src, out);
}

/// Dispatches on the number of taps so that the common filter lengths get
/// fully unrolled kernels with coefficients kept in registers.
///
/// `V` serves the unrolled fixed-length kernels, `VD` the generic fallback:
/// targets without explicit SIMD prefer plain scalar code for the former and
/// a wide array type (vectorized by LLVM) for the latter.
#[inline(always)]
pub(crate) fn poly_rows_any<S, V, const N: usize, VD, const ND: usize, P, O>(
    src: P,
    taps: &[Tap<S>],
    out: O,
) where
    S: Copy,
    V: SimdVec<S, N>,
    VD: SimdVec<S, ND>,
    P: Phases<S>,
    O: Sink<S>,
{
    macro_rules! fixed {
        ($h: literal) => {
            poly_rows::<S, V, N, $h, P, O>(src, taps.try_into().unwrap(), out)
        };
    }
    match taps.len() {
        1 => fixed!(1),
        2 => fixed!(2),
        3 => fixed!(3),
        4 => fixed!(4),
        5 => fixed!(5),
        6 => fixed!(6),
        8 => fixed!(8),
        10 if V::FIXED_TWENTY_TAPS => fixed!(10),
        _ => poly_rows_dyn::<S, VD, ND, P, O>(src, taps, out),
    }
}

/// Each border window has equally many original and extended samples.
/// The left half-width is L - 2, the right one is L - 2 + (n % 2).
/// Since n >= L, even Reflect101 can skip the endpoint without wrapping.
fn fill_border_window<S: Copy + Default>(
    input: &[S],
    window: &mut [S],
    left: bool,
    mode: BorderMode,
) {
    let n = input.len();
    let k = window.len() / 2;
    let (first, second) = window.split_at_mut(k);
    let (outside, edge) = if left {
        second.copy_from_slice(&input[..k]);
        (first, input[0])
    } else {
        first.copy_from_slice(&input[n - k..]);
        (second, input[n - 1])
    };
    match mode {
        BorderMode::Clamp => outside.fill(edge),
        BorderMode::Zeros => outside.fill(S::default()),
        BorderMode::Wrap if left => outside.copy_from_slice(&input[n - k..]),
        BorderMode::Wrap => outside.copy_from_slice(&input[..k]),
        BorderMode::Reflect | BorderMode::Reflect101 => {
            let skip = usize::from(mode == BorderMode::Reflect101);
            let start = if left { skip } else { n - k - skip };
            for (dst, src) in outside.iter_mut().zip(input[start..start + k].iter().rev()) {
                *dst = *src;
            }
        }
    }
}

// Entry points take plain slices: they travel in registers, and the phase /
// sink cursors built from them inside the kernels stay in registers too.
pub(crate) type AnalyzeFn<T> = unsafe fn(&[T], &[T], &[Tap<T>], &mut [T], &mut [T]);
pub(crate) type AnalyzeInterleavedFn<T> = unsafe fn(&[T], &[Tap<T>], &mut [T], &mut [T]);
pub(crate) type SynthesizeFn<T> = unsafe fn(&[T], &[T], &[Tap<T>], &mut [T]);

/// ISA specific polyphase kernels, selected once at executor construction.
///
/// The entries may be compiled with target features; a table is only built
/// (through an `unsafe` constructor) once those features were detected.
pub(crate) struct PolyKernels<T> {
    analyze: AnalyzeFn<T>,
    analyze_interleaved: AnalyzeInterleavedFn<T>,
    synthesize: SynthesizeFn<T>,
}

impl<T> PolyKernels<T> {
    /// # Safety
    /// The CPU must support every target feature the kernels are compiled with.
    pub(crate) unsafe fn new(
        analyze: AnalyzeFn<T>,
        analyze_interleaved: AnalyzeInterleavedFn<T>,
        synthesize: SynthesizeFn<T>,
    ) -> Self {
        Self {
            analyze,
            analyze_interleaved,
            synthesize,
        }
    }

    /// Same table with another interleaved analysis kernel.
    ///
    /// # Safety
    /// As for [`PolyKernels::new`].
    #[cfg_attr(not(all(target_arch = "aarch64", feature = "neon")), allow(dead_code))]
    pub(crate) unsafe fn with_analyze_interleaved(self, kernel: AnalyzeInterleavedFn<T>) -> Self {
        Self {
            analyze_interleaved: kernel,
            ..self
        }
    }

    /// `approx`/`details` from separate phase arrays holding
    /// `approx.len() + taps - 1` samples each.
    pub(crate) fn analyze(
        &self,
        even: &[T],
        odd: &[T],
        taps: &[Tap<T>],
        approx: &mut [T],
        details: &mut [T],
    ) {
        // SAFETY: the table was built for features this CPU supports.
        unsafe { (self.analyze)(even, odd, taps, approx, details) }
    }

    /// `approx`/`details` straight from an interleaved signal holding
    /// `2 * (approx.len() + taps - 1)` samples.
    pub(crate) fn analyze_interleaved(
        &self,
        signal: &[T],
        taps: &[Tap<T>],
        approx: &mut [T],
        details: &mut [T],
    ) {
        // SAFETY: the table was built for features this CPU supports.
        unsafe { (self.analyze_interleaved)(signal, taps, approx, details) }
    }

    /// Interleaved `output` from `approx`/`details` holding
    /// `output.len() / 2 + taps - 1` samples each.
    pub(crate) fn synthesize(
        &self,
        approx: &[T],
        details: &[T],
        taps: &[Tap<T>],
        output: &mut [T],
    ) {
        // SAFETY: the table was built for features this CPU supports.
        unsafe { (self.synthesize)(approx, details, taps, output) }
    }
}

/// Generates a [`PolyKernels`] constructor for a vector type.
///
/// `unsafe name, ... [features]` compiles the kernels with the given target
/// features and makes the constructor `unsafe`; `dyn` picks a different
/// vector type for the generic long filter path.
#[allow(unused)]
macro_rules! define_poly_kernels {
    (unsafe $name: ident, $s: ty, $v: ty => $n: literal, [$($feature: literal),+]) => {
        crate::poly::define_poly_kernels!(@impl [unsafe] $name, $s, $v => $n, $v => $n, [$($feature),+]);
    };
    ($name: ident, $s: ty, $v: ty => $n: literal) => {
        crate::poly::define_poly_kernels!(@impl [] $name, $s, $v => $n, $v => $n, []);
    };
    ($name: ident, $s: ty, $v: ty => $n: literal, dyn $vd: ty => $nd: literal) => {
        crate::poly::define_poly_kernels!(@impl [] $name, $s, $v => $n, $vd => $nd, []);
    };
    (@impl [$($unsafe: tt)?] $name: ident, $s: ty, $v: ty => $n: literal, $vd: ty => $nd: literal,
        [$($feature: literal),*]) => {
        /// # Safety
        /// When `unsafe`, the CPU must support the kernels' target features.
        pub(crate) $($unsafe)? fn $name() -> crate::poly::PolyKernels<$s> {
            use crate::poly::{
                InterleavedPhases, InterleavedSink, SplitPhases, SplitSink, Tap, poly_rows_any,
            };

            $(#[target_feature(enable = $feature)])*
            fn analyze(even: &[$s], odd: &[$s], taps: &[Tap<$s>], u: &mut [$s], v: &mut [$s]) {
                let src = SplitPhases { even, odd };
                poly_rows_any::<$s, $v, $n, $vd, $nd, _, _>(src, taps, SplitSink::new(u, v))
            }

            $(#[target_feature(enable = $feature)])*
            fn analyze_interleaved(x: &[$s], taps: &[Tap<$s>], u: &mut [$s], v: &mut [$s]) {
                let src = InterleavedPhases(x);
                poly_rows_any::<$s, $v, $n, $vd, $nd, _, _>(src, taps, SplitSink::new(u, v))
            }

            $(#[target_feature(enable = $feature)])*
            fn synthesize(even: &[$s], odd: &[$s], taps: &[Tap<$s>], out: &mut [$s]) {
                let src = SplitPhases { even, odd };
                poly_rows_any::<$s, $v, $n, $vd, $nd, _, _>(src, taps, InterleavedSink(out))
            }

            // SAFETY: forwarded to the caller of this constructor when the
            // kernels need target features, trivially true otherwise.
            #[allow(unused_unsafe)]
            unsafe { crate::poly::PolyKernels::new(analyze, analyze_interleaved, synthesize) }
        }
    };
}

#[allow(unused_imports)]
pub(crate) use define_poly_kernels;

// Without explicit SIMD, LLVM handles straight scalar code best for the
// unrolled kernels; the generic long filter loop benefits from 4-wide arrays.
define_poly_kernels!(portable_kernels_f32, f32, PortableScalar<f32> => 1, dyn PortableX4<f32> => 4);
define_poly_kernels!(portable_kernels_f64, f64, PortableScalar<f64> => 1, dyn PortableX4<f64> => 4);

pub(crate) trait PolyKernelsProvider: Sized {
    fn poly_kernels() -> PolyKernels<Self>;
}

macro_rules! provide_poly_kernels {
    ($s: ty, $neon: ident, $avx: ident, $sse: ident, $wasm: ident, $portable: ident) => {
        impl PolyKernelsProvider for $s {
            fn poly_kernels() -> PolyKernels<$s> {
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

provide_poly_kernels!(
    f32,
    neon_poly_kernels_f32,
    avx_poly_kernels_f32,
    sse_poly_kernels_f32,
    wasm_poly_kernels_f32,
    portable_kernels_f32
);
provide_poly_kernels!(
    f64,
    neon_poly_kernels_f64,
    avx_poly_kernels_f64,
    sse_poly_kernels_f64,
    wasm_poly_kernels_f64,
    portable_kernels_f64
);

/// Filter-bank DWT executor for any even number of taps.
pub(crate) struct PolyDwt<T> {
    border_mode: BorderMode,
    filter_length: usize,
    /// Analysis taps `[lp even, lp odd, hp even, hp odd]`.
    forward: Vec<Tap<T>>,
    /// Synthesis taps `[lp even, hp even, lp odd, hp odd]`, time reversed.
    inverse: Vec<Tap<T>>,
    kernels: PolyKernels<T>,
}

impl<T: WaveletSample + PolyKernelsProvider> PolyDwt<T>
where
    f64: AsPrimitive<T>,
{
    pub(crate) fn new(border_mode: BorderMode, wavelet: &[T]) -> Self {
        assert!(
            !wavelet.is_empty() && wavelet.len().is_multiple_of(2),
            "Wavelet must be non-empty and have even length"
        );
        let lp = wavelet;
        let hp = low_pass_to_high(wavelet);
        let (lp_pairs, hp_pairs) = (lp.as_chunks::<2>().0, hp.as_chunks::<2>().0);
        let forward = lp_pairs
            .iter()
            .zip(hp_pairs)
            .map(|(&[le, lo], &[he, ho])| [le, lo, he, ho])
            .collect();
        let inverse = lp_pairs
            .iter()
            .zip(hp_pairs)
            .rev()
            .map(|(&[le, lo], &[he, ho])| [le, he, lo, ho])
            .collect();
        Self {
            border_mode,
            filter_length: lp.len(),
            forward,
            inverse,
            kernels: T::poly_kernels(),
        }
    }
}

impl<T> PolyDwt<T> {
    #[inline]
    fn taps(&self) -> usize {
        self.filter_length / 2
    }
}

impl<T: WaveletSample> PolyDwt<T> {
    /// On AArch64 the portable and NEON split-phase kernels both use
    /// sequential FMAs for short borders. Keep that order even when the
    /// interleaved f64 kernel sums the two phases separately.
    #[cfg(target_arch = "aarch64")]
    fn short_borders(&self, input: &[T], approx: &mut [T], details: &mut [T]) {
        use crate::mla::fmla;
        let n = input.len();
        let last = n / 2;
        let taps = self.forward.as_slice();
        if let [tap] = taps {
            // Only an unpaired final sample needs extending.
            let x = input[n - 1];
            let y = match self.border_mode {
                BorderMode::Wrap => input[0],
                BorderMode::Reflect101 => input[n - 2],
                BorderMode::Clamp | BorderMode::Reflect => x,
                BorderMode::Zeros => T::default(),
            };
            approx[last] = fmla(y, tap[1], x * tap[0]);
            details[last] = fmla(y, tap[3], x * tap[2]);
            return;
        }

        // A four-tap filter needs samples at -2, -1 and n through n + 2.
        let [l2, l1, r0, r1, r2] = match self.border_mode {
            BorderMode::Wrap => [input[n - 2], input[n - 1], input[0], input[1], input[2]],
            BorderMode::Reflect => [input[1], input[0], input[n - 1], input[n - 2], input[n - 3]],
            BorderMode::Reflect101 => {
                [input[2], input[1], input[n - 2], input[n - 3], input[n - 4]]
            }
            BorderMode::Clamp => [input[0], input[0], input[n - 1], input[n - 1], input[n - 1]],
            BorderMode::Zeros => [T::default(); 5],
        };
        let pair = |a: T, b: T, c: T, d: T| {
            let band = |j: usize| {
                let sum = fmla(b, taps[0][j + 1], a * taps[0][j]);
                let sum = fmla(c, taps[1][j], sum);
                fmla(d, taps[1][j + 1], sum)
            };
            (band(0), band(2))
        };
        (approx[0], details[0]) = pair(l2, l1, input[0], input[1]);
        if !n.is_multiple_of(2) {
            (approx[last], details[last]) = pair(input[n - 3], input[n - 2], input[n - 1], r0);
            (approx[last + 1], details[last + 1]) = pair(input[n - 1], r0, r1, r2);
        } else if self.border_mode == BorderMode::Wrap {
            (approx[last], details[last]) = (approx[0], details[0]);
        } else {
            (approx[last], details[last]) = pair(input[n - 2], input[n - 1], r0, r1);
        }
    }

    fn analyze_borders(&self, input: &[T], approx: &mut [T], details: &mut [T], scratch: &mut [T]) {
        let h = self.taps();
        #[cfg(target_arch = "aarch64")]
        if h <= 2 {
            return self.short_borders(input, approx, details);
        }

        let taps = self.forward.as_slice();
        let lo = h - 1;
        let hi = input.len() / 2;
        let mut local;
        let border = if h <= 2 {
            local = [T::default(); 6];
            &mut local[..]
        } else {
            scratch
        };

        if self.border_mode == BorderMode::Wrap && input.len().is_multiple_of(2) {
            // The two edges differ by exactly one period. Split the suffix
            // and prefix straight into phases and filter only the left edge.
            let suffix = &input[input.len() - 2 * lo..];
            let (even, odd) = border[..4 * lo].split_at_mut(2 * lo);
            for i in 0..lo {
                even[i] = suffix[2 * i];
                odd[i] = suffix[2 * i + 1];
                even[lo + i] = input[2 * i];
                odd[lo + i] = input[2 * i + 1];
            }
            self.kernels
                .analyze(even, odd, taps, &mut approx[..lo], &mut details[..lo]);
            approx.copy_within(..lo, hi);
            details.copy_within(..lo, hi);
            return;
        }

        let mut edge = |left, a: &mut [T], d: &mut [T]| {
            let window = &mut border[..2 * (a.len() + lo)];
            fill_border_window(input, window, left, self.border_mode);
            self.kernels.analyze_interleaved(window, taps, a, d);
        };
        if lo > 0 {
            edge(true, &mut approx[..lo], &mut details[..lo]);
        }
        edge(false, &mut approx[hi..], &mut details[hi..]);
    }
}

impl<T: WaveletSample> DwtForwardExecutor<T> for PolyDwt<T>
where
    f64: AsPrimitive<T>,
{
    fn execute_forward(
        &self,
        input: &[T],
        approx: &mut [T],
        details: &mut [T],
    ) -> Result<(), OscletError> {
        let required = self.required_scratch_size(input.len());
        if required == 0 {
            self.execute_forward_with_scratch(input, approx, details, &mut [])
        } else if required <= 64 {
            let mut scratch = [T::default(); 64];
            self.execute_forward_with_scratch(input, approx, details, &mut scratch)
        } else {
            let mut scratch = try_vec![T::default(); required];
            self.execute_forward_with_scratch(input, approx, details, &mut scratch)
        }
    }

    fn execute_forward_with_scratch(
        &self,
        input: &[T],
        approx: &mut [T],
        details: &mut [T],
        scratch: &mut [T],
    ) -> Result<(), OscletError> {
        let l = self.filter_length;
        if input.len() < l {
            return Err(OscletError::MinFilterSize(input.len(), l));
        }
        let half = dwt_length(input.len(), l);
        if approx.len() != half {
            return Err(OscletError::ApproxDetailsSize(approx.len()));
        }
        if details.len() != half {
            return Err(OscletError::ApproxDetailsSize(details.len()));
        }
        let required_size = self.required_scratch_size(input.len());
        if scratch.len() < required_size {
            return Err(OscletError::ScratchSize(required_size, scratch.len()));
        }
        // An even row with two taps is entirely made up of disjoint pairs.
        if l == 2 && input.len().is_multiple_of(2) {
            self.kernels
                .analyze_interleaved(input, &self.forward, approx, details);
            return Ok(());
        }
        // Only the first h - 1 and last h - 1 + (n % 2) outputs
        // need extension. The interior starts at the first input pair.
        self.analyze_borders(input, approx, details, scratch);
        let (lo, hi) = (self.taps() - 1, input.len() / 2);
        self.kernels.analyze_interleaved(
            input,
            &self.forward,
            &mut approx[lo..hi],
            &mut details[lo..hi],
        );
        Ok(())
    }

    fn required_scratch_size(&self, _: usize) -> usize {
        // Up to four taps need at most six border samples, held locally.
        if self.filter_length <= 4 {
            return 0;
        }
        // The larger border window has at most 2h - 1 pairs.
        2 * (2 * self.taps() - 1)
    }

    fn dwt_size(&self, input_length: usize) -> DwtSize {
        DwtSize::new(dwt_length(input_length, self.filter_length))
    }
}

impl<T: WaveletSample> DwtInverseExecutor<T> for PolyDwt<T>
where
    f64: AsPrimitive<T>,
{
    fn execute_inverse(
        &self,
        approx: &[T],
        details: &[T],
        output: &mut [T],
    ) -> Result<(), OscletError> {
        if approx.len() != details.len() {
            return Err(OscletError::ApproxDetailsNotMatches(
                approx.len(),
                details.len(),
            ));
        }
        let h = self.taps();
        if approx.len() < h {
            return Err(OscletError::MinFilterSize(approx.len(), h));
        }
        let rec_len = idwt_length(approx.len(), self.filter_length);
        if output.len() != rec_len {
            return Err(OscletError::OutputSizeIsNotValid(output.len(), rec_len));
        }
        self.kernels
            .synthesize(approx, details, &self.inverse, output);
        Ok(())
    }

    fn idwt_size(&self, input_length: DwtSize) -> usize {
        idwt_length(input_length.approx_length, self.filter_length)
    }
}

impl<T: WaveletSample> IncompleteDwtExecutor<T> for PolyDwt<T>
where
    f64: AsPrimitive<T>,
{
    fn filter_length(&self) -> usize {
        self.filter_length
    }
}

#[cfg(test)]
mod tests;
