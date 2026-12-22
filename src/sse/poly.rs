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
//! SSE4.1 backend (no FMA: multiply and add stay separate).
//!
//! The vectors are only used by kernels compiled with `sse4.1` whose table is
//! built after runtime detection, which makes the intrinsic calls below
//! sound; every load/store gets a whole array.
use crate::lifting::define_lift_kernels;
use crate::poly::define_poly_kernels;
use crate::simd::{ScalarPlain, SimdVec};
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[derive(Copy, Clone)]
#[repr(transparent)]
pub(crate) struct SseF32(__m128);

impl SimdVec<f32, 4> for SseF32 {
    const UNROLL_LIFT_FORWARD: bool = true;
    const UNROLL_LIFT_INVERSE: bool = true;
    type Scalar = ScalarPlain<f32>;

    #[inline(always)]
    fn splat(v: f32) -> Self {
        Self(unsafe { _mm_set1_ps(v) })
    }
    #[inline(always)]
    fn load(src: &[f32; 4]) -> Self {
        Self(unsafe { _mm_loadu_ps(src.as_ptr()) })
    }
    #[inline(always)]
    fn store(self, dst: &mut [f32; 4]) {
        unsafe { _mm_storeu_ps(dst.as_mut_ptr(), self.0) }
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Self(unsafe { _mm_add_ps(self.0, b.0) })
    }
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        Self(unsafe { _mm_mul_ps(self.0, b.0) })
    }
    #[inline(always)]
    fn mla(self, a: Self, b: Self) -> Self {
        self.add(a.mul(b))
    }
    #[inline(always)]
    fn load_deinterleave(src: &[[f32; 4]; 2]) -> (Self, Self) {
        let (Self(a), Self(b)) = (Self::load(&src[0]), Self::load(&src[1]));
        unsafe {
            (
                Self(_mm_shuffle_ps::<0b10_00_10_00>(a, b)),
                Self(_mm_shuffle_ps::<0b11_01_11_01>(a, b)),
            )
        }
    }
    #[inline(always)]
    fn store_interleave(a: Self, b: Self, dst: &mut [[f32; 4]; 2]) {
        let (lo, hi) = unsafe { (_mm_unpacklo_ps(a.0, b.0), _mm_unpackhi_ps(a.0, b.0)) };
        Self(lo).store(&mut dst[0]);
        Self(hi).store(&mut dst[1]);
    }
}

#[derive(Copy, Clone)]
#[repr(transparent)]
pub(crate) struct SseF64(__m128d);

impl SimdVec<f64, 2> for SseF64 {
    const UNROLL_LIFT_FORWARD: bool = true;
    const UNROLL_LIFT_INVERSE: bool = true;
    type Scalar = ScalarPlain<f64>;

    #[inline(always)]
    fn splat(v: f64) -> Self {
        Self(unsafe { _mm_set1_pd(v) })
    }
    #[inline(always)]
    fn load(src: &[f64; 2]) -> Self {
        Self(unsafe { _mm_loadu_pd(src.as_ptr()) })
    }
    #[inline(always)]
    fn store(self, dst: &mut [f64; 2]) {
        unsafe { _mm_storeu_pd(dst.as_mut_ptr(), self.0) }
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Self(unsafe { _mm_add_pd(self.0, b.0) })
    }
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        Self(unsafe { _mm_mul_pd(self.0, b.0) })
    }
    #[inline(always)]
    fn mla(self, a: Self, b: Self) -> Self {
        self.add(a.mul(b))
    }
    #[inline(always)]
    fn load_deinterleave(src: &[[f64; 2]; 2]) -> (Self, Self) {
        let (Self(a), Self(b)) = (Self::load(&src[0]), Self::load(&src[1]));
        unsafe { (Self(_mm_unpacklo_pd(a, b)), Self(_mm_unpackhi_pd(a, b))) }
    }
    #[inline(always)]
    fn store_interleave(a: Self, b: Self, dst: &mut [[f64; 2]; 2]) {
        let (lo, hi) = unsafe { (_mm_unpacklo_pd(a.0, b.0), _mm_unpackhi_pd(a.0, b.0)) };
        Self(lo).store(&mut dst[0]);
        Self(hi).store(&mut dst[1]);
    }
}

define_poly_kernels!(unsafe sse_poly_kernels_f32, f32, SseF32 => 4, ["sse4.1"]);
define_poly_kernels!(unsafe sse_poly_kernels_f64, f64, SseF64 => 2, ["sse4.1"]);

define_lift_kernels!(unsafe sse_lift_f32, f32, SseF32 => 4, ["sse4.1"]);
define_lift_kernels!(unsafe sse_lift_f64, f64, SseF64 => 2, ["sse4.1"]);
