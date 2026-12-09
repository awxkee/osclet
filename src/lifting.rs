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
//! Vectorized building blocks for lifting-scheme wavelets (CDF 5/3, CDF 9/7).
//!
//! Every primitive is written once over whole `N` lane chunks and returns
//! how many items it handled; the kernel wrappers finish the remainder with
//! the one lane flavor of the same vector type.
use crate::mla::fmla;
use crate::simd::{PortableScalar, SimdVec};
use crate::{OscletError, WaveletSample};
use num_traits::AsPrimitive;

/// `even[i] = src[2i]`, `odd[i] = src[2i + 1]`.
#[inline(always)]
pub(crate) fn split<S: Copy, V: SimdVec<S, N>, const N: usize>(
    src: &[S],
    even: &mut [S],
    odd: &mut [S],
) -> usize {
    let (even, _) = even.as_chunks_mut::<N>();
    let (odd, _) = odd.as_chunks_mut::<N>();
    let (src, _) = src.as_chunks::<N>();
    let (src, _) = src.as_chunks::<2>();
    let mut done = 0;
    for ((pair, even), odd) in src.iter().zip(even).zip(odd) {
        let (e, o) = V::load_deinterleave(pair);
        e.store(even);
        o.store(odd);
        done += N;
    }
    done
}

/// `dst[2i] = even[i]`, `dst[2i + 1] = odd[i]`.
#[inline(always)]
pub(crate) fn merge<S: Copy, V: SimdVec<S, N>, const N: usize>(
    even: &[S],
    odd: &[S],
    dst: &mut [S],
) -> usize {
    let (dst, _) = dst.as_chunks_mut::<N>();
    let (dst, _) = dst.as_chunks_mut::<2>();
    let (even, _) = even.as_chunks::<N>();
    let (odd, _) = odd.as_chunks::<N>();
    let mut done = 0;
    for ((dst, even), odd) in dst.iter_mut().zip(even).zip(odd) {
        V::store_interleave(V::load(even), V::load(odd), dst);
        done += N;
    }
    done
}

/// `dst[i] += c * (src[i] + src[i + 1])`, `src` is longer than `dst`.
#[inline(always)]
pub(crate) fn lift<S: Copy, V: SimdVec<S, N>, const N: usize>(
    dst: &mut [S],
    src: &[S],
    c: S,
) -> usize {
    let (dst, _) = dst.as_chunks_mut::<N>();
    let done = dst.len() * N;
    let (left, _) = src[..done].as_chunks::<N>();
    let (right, _) = src[1..=done].as_chunks::<N>();
    let c = V::splat(c);
    for ((dst, left), right) in dst.iter_mut().zip(left).zip(right) {
        V::load(dst)
            .mla(V::load(left).add(V::load(right)), c)
            .store(dst);
    }
    done
}

/// `x[i] *= k`.
#[inline(always)]
pub(crate) fn scale<S: Copy, V: SimdVec<S, N>, const N: usize>(x: &mut [S], k: S) -> usize {
    let (x, _) = x.as_chunks_mut::<N>();
    let k = V::splat(k);
    for x in x.iter_mut() {
        V::load(x).mul(k).store(x);
    }
    x.len() * N
}

/// Fused final inverse predict and interleave:
/// `dst[2i] = even[i]`, `dst[2i + 1] = odd[i] + c * (even[i] + even[i + 1])`,
/// `even` is longer than `odd`.
#[inline(always)]
pub(crate) fn predict_merge<S: Copy, V: SimdVec<S, N>, const N: usize>(
    dst: &mut [S],
    even: &[S],
    odd: &[S],
    c: S,
) -> usize {
    let (odd, _) = odd.as_chunks::<N>();
    let done = odd.len() * N;
    let (left, _) = even[..done].as_chunks::<N>();
    let (right, _) = even[1..=done].as_chunks::<N>();
    let (dst, _) = dst[..2 * done].as_chunks_mut::<N>();
    let (dst, _) = dst.as_chunks_mut::<2>();
    let c = V::splat(c);
    for (((dst, odd), left), right) in dst.iter_mut().zip(odd).zip(left).zip(right) {
        let e = V::load(left);
        let o = V::load(odd).mla(e.add(V::load(right)), c);
        V::store_interleave(e, o, dst);
    }
    done
}

type SplitFn<T> = unsafe fn(&[T], &mut [T], &mut [T]);
type MergeFn<T> = unsafe fn(&[T], &[T], &mut [T]);
type LiftFn<T> = unsafe fn(&mut [T], &[T], T);
type ScaleFn<T> = unsafe fn(&mut [T], T);
type PredictMergeFn<T> = unsafe fn(&mut [T], &[T], &[T], T);

/// ISA specific lifting primitives; see [`crate::poly::PolyKernels`] for the
/// safety contract of the table.
pub(crate) struct LiftKernels<T> {
    split: SplitFn<T>,
    merge: MergeFn<T>,
    lift: LiftFn<T>,
    scale: ScaleFn<T>,
    predict_merge: PredictMergeFn<T>,
}

impl<T> LiftKernels<T> {
    /// # Safety
    /// The CPU must support every target feature the kernels are compiled with.
    pub(crate) fn new(
        split: SplitFn<T>,
        merge: MergeFn<T>,
        lift: LiftFn<T>,
        scale: ScaleFn<T>,
        predict_merge: PredictMergeFn<T>,
    ) -> Self {
        Self {
            split,
            merge,
            lift,
            scale,
            predict_merge,
        }
    }

    /// `even[i] = src[2i]`, `odd[i] = src[2i + 1]` for `i < even.len()`.
    fn split(&self, src: &[T], even: &mut [T], odd: &mut [T]) {
        // SAFETY: the table was built for features this CPU supports.
        unsafe { (self.split)(src, even, odd) }
    }

    /// `dst[2i] = even[i]`, `dst[2i + 1] = odd[i]` for `i < even.len()`.
    fn merge(&self, even: &[T], odd: &[T], dst: &mut [T]) {
        // SAFETY: the table was built for features this CPU supports.
        unsafe { (self.merge)(even, odd, dst) }
    }

    /// `dst[i] += c * (src[i] + src[i + 1])` for `i < dst.len()`.
    fn lift(&self, dst: &mut [T], src: &[T], c: T) {
        // SAFETY: the table was built for features this CPU supports.
        unsafe { (self.lift)(dst, src, c) }
    }

    /// `x[i] *= k`
    fn scale(&self, x: &mut [T], k: T) {
        // SAFETY: the table was built for features this CPU supports.
        unsafe { (self.scale)(x, k) }
    }

    /// `dst[2i] = even[i]`, `dst[2i + 1] = odd[i] + c * (even[i] + even[i + 1])`
    /// for `i < odd.len()`.
    fn predict_merge(&self, dst: &mut [T], even: &[T], odd: &[T], c: T) {
        // SAFETY: the table was built for features this CPU supports.
        unsafe { (self.predict_merge)(dst, even, odd, c) }
    }
}

/// Generates a [`LiftKernels`] constructor for a vector type, see
/// [`crate::poly::define_poly_kernels`] for the `unsafe` / features form.
#[allow(unused)]
macro_rules! define_lift_kernels {
    (unsafe $name: ident, $s: ty, $v: ty => $n: literal, [$($feature: literal),+]) => {
        crate::lifting::define_lift_kernels!(@impl [unsafe] $name, $s, $v => $n, [$($feature),+]);
    };
    ($name: ident, $s: ty, $v: ty => $n: literal) => {
        crate::lifting::define_lift_kernels!(@impl [] $name, $s, $v => $n, []);
    };
    (@impl [$($unsafe: tt)?] $name: ident, $s: ty, $v: ty => $n: literal, [$($feature: literal),*]) => {
        /// # Safety
        /// When `unsafe`, the CPU must support the kernels' target features.
        pub(crate) $($unsafe)? fn $name() -> crate::lifting::LiftKernels<$s> {
            use crate::lifting as l;
            use crate::simd::SimdVec;
            type One = <$v as SimdVec<$s, $n>>::Scalar;

            $(#[target_feature(enable = $feature)])*
            fn split(src: &[$s], even: &mut [$s], odd: &mut [$s]) {
                assert!(even.len() == odd.len() && src.len() >= 2 * even.len());
                let k = l::split::<$s, $v, $n>(src, even, odd);
                l::split::<$s, One, 1>(&src[2 * k..], &mut even[k..], &mut odd[k..]);
            }

            $(#[target_feature(enable = $feature)])*
            fn merge(even: &[$s], odd: &[$s], dst: &mut [$s]) {
                assert!(even.len() == odd.len() && dst.len() >= 2 * even.len());
                let k = l::merge::<$s, $v, $n>(even, odd, dst);
                l::merge::<$s, One, 1>(&even[k..], &odd[k..], &mut dst[2 * k..]);
            }

            $(#[target_feature(enable = $feature)])*
            fn lift(dst: &mut [$s], src: &[$s], c: $s) {
                assert!(src.len() > dst.len());
                let k = l::lift::<$s, $v, $n>(dst, src, c);
                l::lift::<$s, One, 1>(&mut dst[k..], &src[k..], c);
            }

            $(#[target_feature(enable = $feature)])*
            fn scale(x: &mut [$s], k: $s) {
                let done = l::scale::<$s, $v, $n>(x, k);
                l::scale::<$s, One, 1>(&mut x[done..], k);
            }

            $(#[target_feature(enable = $feature)])*
            fn predict_merge(dst: &mut [$s], even: &[$s], odd: &[$s], c: $s) {
                assert!(even.len() > odd.len() && dst.len() >= 2 * odd.len());
                let k = l::predict_merge::<$s, $v, $n>(dst, even, odd, c);
                l::predict_merge::<$s, One, 1>(&mut dst[2 * k..], &even[k..], &odd[k..], c);
            }

            // SAFETY: forwarded to the caller of this constructor when the
            // kernels need target features, trivially true otherwise.
            #[allow(unused_unsafe)]
            unsafe { l::LiftKernels::new(split, merge, lift, scale, predict_merge) }
        }
    };
}

#[allow(unused_imports)]
pub(crate) use define_lift_kernels;

define_lift_kernels!(portable_lift_f32, f32, PortableScalar<f32> => 1);
define_lift_kernels!(portable_lift_f64, f64, PortableScalar<f64> => 1);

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

/// One lifting step over the even/odd phases with whole-sample symmetric
/// boundary extension.
#[derive(Copy, Clone)]
pub(crate) enum LiftStep {
    /// `odd[i] += c * (even[i] + even[i + 1])`
    Predict(f64),
    /// `even[i] += c * (odd[i - 1] + odd[i])`
    Update(f64),
}

impl<T: WaveletSample> LiftKernels<T>
where
    f64: AsPrimitive<T>,
{
    /// Applies a lifting step in place. `even.len()` is `ceil(n / 2)` and
    /// `odd.len()` is `floor(n / 2)`, `odd` is non-empty.
    pub(crate) fn step(&self, even: &mut [T], odd: &mut [T], step: LiftStep) {
        let (alen, dlen) = (even.len(), odd.len());
        debug_assert!(dlen >= 1 && (alen == dlen || alen == dlen + 1));
        let two: T = 2f64.as_();
        match step {
            LiftStep::Predict(c) => {
                let c: T = c.as_();
                // the last odd sample has no right neighbor when n is even
                let count = dlen.min(alen - 1);
                self.lift(&mut odd[..count], &even[..=count], c);
                if count < dlen {
                    let i = dlen - 1;
                    odd[i] = fmla(even[i] * two, c, odd[i]);
                }
            }
            LiftStep::Update(c) => {
                let c: T = c.as_();
                even[0] = fmla(odd[0] * two, c, even[0]);
                if dlen > 1 {
                    self.lift(&mut even[1..dlen], odd, c);
                }
                if alen > dlen {
                    let i = alen - 1;
                    even[i] = fmla(odd[dlen - 1] * two, c, even[i]);
                }
            }
        }
    }

    pub(crate) fn forward(
        &self,
        input: &[T],
        approx: &mut [T],
        details: &mut [T],
        steps: &[LiftStep],
        scale: Option<(f64, f64)>,
    ) {
        let n = input.len();
        let (alen, dlen) = (approx.len(), details.len());
        debug_assert!(alen == n.div_ceil(2) && dlen == n / 2);
        self.split(input, &mut approx[..dlen], details);
        if alen > dlen {
            approx[alen - 1] = input[n - 1];
        }
        for &s in steps {
            self.step(approx, details, s);
        }
        if let Some((k, inv_k)) = scale {
            self.scale(approx, k.as_());
            self.scale(details, inv_k.as_());
        }
    }

    pub(crate) fn inverse(
        &self,
        approx: &[T],
        details: &[T],
        output: &mut [T],
        steps: &[LiftStep],
        scale: Option<(f64, f64)>,
    ) -> Result<(), OscletError> {
        let (alen, dlen) = (approx.len(), details.len());
        let mut scratch: Vec<T> = Vec::new();
        scratch
            .try_reserve_exact(alen + dlen)
            .map_err(|_| OscletError::OutOfMemory(alen + dlen))?;
        scratch.extend_from_slice(approx);
        scratch.extend_from_slice(details);
        let (even, odd) = scratch.split_at_mut(alen);
        if let Some((k, inv_k)) = scale {
            self.scale(even, inv_k.as_());
            self.scale(odd, k.as_());
        }
        let inverse = |s: LiftStep| match s {
            LiftStep::Predict(c) => LiftStep::Predict(-c),
            LiftStep::Update(c) => LiftStep::Update(-c),
        };
        // The final predict step is fused with interleaving into `output`.
        let (last, rest) = match steps.split_first() {
            Some((&LiftStep::Predict(c), rest)) => (Some(-c), rest),
            _ => (None, steps),
        };
        for &s in rest.iter().rev() {
            self.step(even, odd, inverse(s));
        }
        match last {
            Some(c) => {
                let c: T = c.as_();
                let count = dlen.min(alen - 1);
                self.predict_merge(output, &even[..=count], &odd[..count], c);
                if count < dlen {
                    // even signal length: mirrored right neighbor
                    let i = dlen - 1;
                    output[2 * i] = even[i];
                    output[2 * i + 1] = fmla(even[i] * 2f64.as_(), c, odd[i]);
                }
            }
            None => self.merge(&even[..dlen], odd, output),
        }
        if alen > dlen {
            output[2 * dlen] = even[alen - 1];
        }
        Ok(())
    }
}
