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
//! AVX2 + FMA backend.
//!
//! The vectors are only used by kernels compiled with `avx2,fma` whose table
//! is built after runtime detection, which makes the intrinsic calls below
//! sound; every load/store gets a whole array.
use crate::lifting::define_lift_kernels;
use crate::modwt::dilated::define_dilated_kernel;
use crate::poly::define_poly_kernels;
use crate::simd::{ScalarFma, SimdVec};
use std::arch::x86_64::*;

#[derive(Copy, Clone)]
#[repr(transparent)]
pub(crate) struct AvxF32(__m256);

impl SimdVec<f32, 8> for AvxF32 {
    const UNROLL_LIFT_FORWARD: bool = true;
    const UNROLL_LIFT_INVERSE: bool = true;
    type Scalar = ScalarFma<f32>;

    #[inline(always)]
    fn splat(v: f32) -> Self {
        Self(unsafe { _mm256_set1_ps(v) })
    }
    #[inline(always)]
    fn load(src: &[f32; 8]) -> Self {
        Self(unsafe { _mm256_loadu_ps(src.as_ptr()) })
    }
    #[inline(always)]
    fn store(self, dst: &mut [f32; 8]) {
        unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), self.0) }
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Self(unsafe { _mm256_add_ps(self.0, b.0) })
    }
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        Self(unsafe { _mm256_mul_ps(self.0, b.0) })
    }
    #[inline(always)]
    fn mla(self, a: Self, b: Self) -> Self {
        Self(unsafe { _mm256_fmadd_ps(a.0, b.0, self.0) })
    }
    #[inline(always)]
    fn load_deinterleave(src: &[[f32; 8]; 2]) -> (Self, Self) {
        let (Self(a), Self(b)) = (Self::load(&src[0]), Self::load(&src[1]));
        unsafe {
            // Swapping halves first costs one operation per vector on every
            // CPU, unlike a full 64-bit lane permute, and has less latency.
            let lo = _mm256_permute2f128_ps::<0x20>(a, b);
            let hi = _mm256_permute2f128_ps::<0x31>(a, b);
            let e = _mm256_shuffle_ps::<0b10_00_10_00>(lo, hi);
            let o = _mm256_shuffle_ps::<0b11_01_11_01>(lo, hi);
            (Self(e), Self(o))
        }
    }
    #[inline(always)]
    fn store_interleave(a: Self, b: Self, dst: &mut [[f32; 8]; 2]) {
        let (lo, hi) = unsafe {
            let lo = _mm256_unpacklo_ps(a.0, b.0);
            let hi = _mm256_unpackhi_ps(a.0, b.0);
            (
                _mm256_permute2f128_ps::<0x20>(lo, hi),
                _mm256_permute2f128_ps::<0x31>(lo, hi),
            )
        };
        Self(lo).store(&mut dst[0]);
        Self(hi).store(&mut dst[1]);
    }
    #[inline(always)]
    fn delay(self, prev: Self) -> Self {
        unsafe {
            // [p4..p7 | x0..x3], then shift each half up by one lane
            let mid = _mm256_permute2f128_ps::<0x21>(prev.0, self.0);
            let (x, mid) = (_mm256_castps_si256(self.0), _mm256_castps_si256(mid));
            Self(_mm256_castsi256_ps(_mm256_alignr_epi8::<12>(x, mid)))
        }
    }
}

#[derive(Copy, Clone)]
#[repr(transparent)]
pub(crate) struct AvxF64(__m256d);

impl SimdVec<f64, 4> for AvxF64 {
    const UNROLL_LIFT_FORWARD: bool = true;
    const UNROLL_LIFT_INVERSE: bool = true;
    type Scalar = ScalarFma<f64>;

    #[inline(always)]
    fn splat(v: f64) -> Self {
        Self(unsafe { _mm256_set1_pd(v) })
    }
    #[inline(always)]
    fn load(src: &[f64; 4]) -> Self {
        Self(unsafe { _mm256_loadu_pd(src.as_ptr()) })
    }
    #[inline(always)]
    fn store(self, dst: &mut [f64; 4]) {
        unsafe { _mm256_storeu_pd(dst.as_mut_ptr(), self.0) }
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Self(unsafe { _mm256_add_pd(self.0, b.0) })
    }
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        Self(unsafe { _mm256_mul_pd(self.0, b.0) })
    }
    #[inline(always)]
    fn mla(self, a: Self, b: Self) -> Self {
        Self(unsafe { _mm256_fmadd_pd(a.0, b.0, self.0) })
    }
    #[inline(always)]
    fn load_deinterleave(src: &[[f64; 4]; 2]) -> (Self, Self) {
        let (Self(a), Self(b)) = (Self::load(&src[0]), Self::load(&src[1]));
        unsafe {
            let lo = _mm256_permute2f128_pd::<0x20>(a, b);
            let hi = _mm256_permute2f128_pd::<0x31>(a, b);
            let e = _mm256_unpacklo_pd(lo, hi);
            let o = _mm256_unpackhi_pd(lo, hi);
            (Self(e), Self(o))
        }
    }
    #[inline(always)]
    fn store_interleave(a: Self, b: Self, dst: &mut [[f64; 4]; 2]) {
        let (lo, hi) = unsafe {
            let lo = _mm256_unpacklo_pd(a.0, b.0);
            let hi = _mm256_unpackhi_pd(a.0, b.0);
            (
                _mm256_permute2f128_pd::<0x20>(lo, hi),
                _mm256_permute2f128_pd::<0x31>(lo, hi),
            )
        };
        Self(lo).store(&mut dst[0]);
        Self(hi).store(&mut dst[1]);
    }
    #[inline(always)]
    fn delay(self, prev: Self) -> Self {
        unsafe {
            let mid = _mm256_permute2f128_pd::<0x21>(prev.0, self.0);
            Self(_mm256_shuffle_pd::<0b0101>(mid, self.0))
        }
    }
}

define_poly_kernels!(unsafe avx_poly_kernels_f32, f32, AvxF32 => 8, ["avx2", "fma"]);
define_poly_kernels!(unsafe avx_poly_kernels_f64, f64, AvxF64 => 4, ["avx2", "fma"]);

define_lift_kernels!(unsafe avx_lift_f32, f32, AvxF32 => 8, ["avx2", "fma"]);
define_lift_kernels!(unsafe avx_lift_f64, f64, AvxF64 => 4, ["avx2", "fma"]);

define_dilated_kernel!(unsafe avx_dilated_f32, f32, ["avx2", "fma"]);
define_dilated_kernel!(unsafe avx_dilated_f64, f64, ["avx2", "fma"]);
