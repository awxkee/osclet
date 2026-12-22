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
//! Minimal SIMD vector abstraction shared by the polyphase and lifting kernels.
//!
//! Vectors load from and store to fixed size arrays, so kernels are written
//! with `as_chunks`/`first_chunk` and never touch raw pointers; the only
//! `unsafe` left is the ISA intrinsic call inside each backend.
use crate::mla::fmla;
use num_traits::MulAdd;
use std::ops::{Add, Mul};

/// `[f(0), f(1), .., f(K - 1)]` expanded in place: `array!(K, |i| f(i))`.
///
/// Kernels run inside `#[target_feature]` functions, and an intrinsic is only
/// inlined into a function enabling its feature. A closure (as taken by
/// `std::array::from_fn` or `map`) is a function of its own without those
/// features, so on ISAs that are not baseline (AVX2, SIMD128) every vector
/// operation in it would stay an out of line call. Expanding the loop in the
/// caller keeps them in the kernel.
macro_rules! array {
    ($k:expr, |$i:ident| $e:expr) => {{
        let mut out = {
            let $i: usize = 0;
            [$e; $k]
        };
        for $i in 1..$k {
            out[$i] = $e;
        }
        out
    }};
}
pub(crate) use array;

/// `N` lanes of `S`.
///
/// Backends built on ISA intrinsics may only run in code compiled with the
/// matching target features: their kernel tables are selected after runtime
/// feature detection, see [`crate::poly::PolyKernels`].
pub(crate) trait SimdVec<S: Copy, const N: usize>: Copy {
    /// Output blocks per loop iteration: enough independent accumulator
    /// chains to hide FMA latency without spilling registers.
    const UNROLL: usize = 2;
    /// Process four blocks for four-tap filters and runtime filters.
    /// Both keep few coefficients live, leaving room for more accumulators.
    const UNROLL_FOUR_TAP_AND_DYNAMIC: bool = false;
    /// Run 20-tap filters with the fixed-length kernel. Its 40 coefficients
    /// only fit in registers with lane indexed FMA; elsewhere they spill and
    /// the runtime-length kernel is faster.
    const FIXED_TWENTY_TAPS: bool = false;
    /// Process four consecutive lifting blocks together to hide arithmetic
    /// latency. Interleaved loads and stores have different costs.
    const UNROLL_LIFT_FORWARD: bool = false;
    const UNROLL_LIFT_INVERSE: bool = false;
    /// One lane flavor with identical rounding, used for tails.
    type Scalar: SimdVec<S, 1>;

    fn splat(v: S) -> Self;
    fn load(src: &[S; N]) -> Self;
    fn store(self, dst: &mut [S; N]);
    fn add(self, b: Self) -> Self;
    fn mul(self, b: Self) -> Self;
    /// `self + a * b`
    fn mla(self, a: Self, b: Self) -> Self;
    /// Splits `2 * N` consecutive items into their even and odd lanes.
    fn load_deinterleave(src: &[[S; N]; 2]) -> (Self, Self);
    /// Writes `[a0, b0, a1, b1, ...]`.
    fn store_interleave(a: Self, b: Self, dst: &mut [[S; N]; 2]);

    /// Prepends the last lane of `prev` and drops the last lane of `self`.
    /// This lowers to a single EXT on NEON, including for unaligned inputs.
    #[inline(always)]
    fn delay(self, prev: Self) -> Self
    where
        S: Default,
    {
        let mut lanes = [S::default(); N];
        self.store(&mut lanes);
        let mut delayed = [prev.last(); N];
        delayed[1..].copy_from_slice(&lanes[..N - 1]);
        Self::load(&delayed)
    }
    #[inline(always)]
    fn last(self) -> S
    where
        S: Default,
    {
        let mut lanes = [S::default(); N];
        self.store(&mut lanes);
        lanes[N - 1]
    }

    /// Prepares filter coefficients for [`SimdVec::mla_k`] / [`SimdVec::mul_k`].
    /// By default every coefficient gets its own broadcast vector; ISAs with
    /// lane indexed FMA pack several coefficients per register instead.
    #[inline(always)]
    fn prep_coeffs<const H: usize>(c: &[S; H]) -> [Self; H] {
        array!(H, |i| Self::splat(c[i]))
    }
    /// `self + a * c[k]` with `c` from [`SimdVec::prep_coeffs`].
    #[inline(always)]
    fn mla_k<const H: usize>(self, a: Self, c: &[Self; H], k: usize) -> Self {
        self.mla(a, c[k])
    }
    /// `a * c[k]` with `c` from [`SimdVec::prep_coeffs`].
    #[inline(always)]
    fn mul_k<const H: usize>(a: Self, c: &[Self; H], k: usize) -> Self {
        a.mul(c[k])
    }
}

macro_rules! scalar_vec {
    ($(#[$meta: meta])* $name: ident, $mla: expr) => {
        $(#[$meta])*
        // each flavor is only used by some ISA backends / feature sets
        #[allow(dead_code)]
        #[derive(Copy, Clone)]
        pub(crate) struct $name<S>(S);

        impl<S: Copy + Add<S, Output = S> + Mul<S, Output = S> + MulAdd<S, Output = S>>
            SimdVec<S, 1> for $name<S>
        {
            type Scalar = Self;

            #[inline(always)]
            fn splat(v: S) -> Self {
                Self(v)
            }
            #[inline(always)]
            fn load(src: &[S; 1]) -> Self {
                Self(src[0])
            }
            #[inline(always)]
            fn store(self, dst: &mut [S; 1]) {
                dst[0] = self.0;
            }
            #[inline(always)]
            fn add(self, b: Self) -> Self {
                Self(self.0 + b.0)
            }
            #[inline(always)]
            fn mul(self, b: Self) -> Self {
                Self(self.0 * b.0)
            }
            #[inline(always)]
            fn mla(self, a: Self, b: Self) -> Self {
                let f: fn(S, S, S) -> S = $mla;
                Self(f(self.0, a.0, b.0))
            }
            #[inline(always)]
            fn load_deinterleave(src: &[[S; 1]; 2]) -> (Self, Self) {
                (Self(src[0][0]), Self(src[1][0]))
            }
            #[inline(always)]
            fn store_interleave(a: Self, b: Self, dst: &mut [[S; 1]; 2]) {
                *dst = [[a.0], [b.0]];
            }
        }
    };
}

scalar_vec!(
    /// Scalar with fused multiply-add (aarch64, x86 with FMA).
    ScalarFma,
    |acc, a, b| MulAdd::mul_add(a, b, acc)
);
scalar_vec!(
    /// Scalar with separate multiply and add (no hardware FMA guaranteed).
    ScalarPlain,
    |acc, a, b| a * b + acc
);

/// Scalar flavor of the portable fallback, rounding like [`fmla`].
#[cfg(any(
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "fma"
    ),
    target_arch = "aarch64"
))]
pub(crate) type PortableScalar<S> = ScalarFma<S>;
#[cfg(not(any(
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "fma"
    ),
    target_arch = "aarch64"
)))]
pub(crate) type PortableScalar<S> = ScalarPlain<S>;

/// Four lanes of plain arrays; lets LLVM's SLP vectorizer map the generic
/// long filter loop onto whatever SIMD the baseline target offers.
#[derive(Copy, Clone)]
pub(crate) struct PortableX4<S>([S; 4]);

impl<S: Copy + Add<S, Output = S> + Mul<S, Output = S> + MulAdd<S, Output = S>> SimdVec<S, 4>
    for PortableX4<S>
{
    // LLVM vectorizes the four-block f32 split well. Keep the inverse
    // and wider f64 arithmetic in the smaller loop.
    const UNROLL_LIFT_FORWARD: bool = size_of::<S>() == 4;
    type Scalar = PortableScalar<S>;

    #[inline(always)]
    fn splat(v: S) -> Self {
        // Explicit lanes avoid a memset_pattern16 call for constant gains on Darwin.
        Self([v, v, v, v])
    }
    #[inline(always)]
    fn load(src: &[S; 4]) -> Self {
        Self(*src)
    }
    #[inline(always)]
    fn store(self, dst: &mut [S; 4]) {
        *dst = self.0;
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] + b.0[i]))
    }
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] * b.0[i]))
    }
    #[inline(always)]
    fn mla(self, a: Self, b: Self) -> Self {
        Self(std::array::from_fn(|i| fmla(a.0[i], b.0[i], self.0[i])))
    }
    #[inline(always)]
    fn load_deinterleave(src: &[[S; 4]; 2]) -> (Self, Self) {
        let [a, b] = *src;
        (
            Self([a[0], a[2], b[0], b[2]]),
            Self([a[1], a[3], b[1], b[3]]),
        )
    }
    #[inline(always)]
    fn store_interleave(a: Self, b: Self, dst: &mut [[S; 4]; 2]) {
        let ([a0, a1, a2, a3], [b0, b1, b2, b3]) = (a.0, b.0);
        *dst = [[a0, b0, a1, b1], [a2, b2, a3, b3]];
    }
}
