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
//! WebAssembly SIMD128 backend.
//!
//! wasm has no runtime feature detection: a module containing these
//! `simd128` kernels only validates on SIMD capable engines. Arithmetic
//! intrinsics are safe; `unsafe` only remains around the pointer based
//! load/store, which always get a whole array.
use crate::lifting::define_lift_kernels;
use crate::poly::define_poly_kernels;
use crate::simd::{ScalarPlain, SimdVec};
use std::arch::wasm32::*;

#[inline(always)]
fn ld<S, const N: usize>(src: &[S; N]) -> v128 {
    const { assert!(size_of::<[S; N]>() == 16) };
    // SAFETY: reads exactly the 16 bytes of `src`.
    unsafe { v128_load(src.as_ptr() as *const v128) }
}

#[inline(always)]
fn st<S, const N: usize>(dst: &mut [S; N], v: v128) {
    const { assert!(size_of::<[S; N]>() == 16) };
    // SAFETY: writes exactly the 16 bytes of `dst`.
    unsafe { v128_store(dst.as_mut_ptr() as *mut v128, v) }
}

#[derive(Copy, Clone)]
#[repr(transparent)]
pub(crate) struct WasmF32(v128);

impl SimdVec<f32, 4> for WasmF32 {
    const UNROLL: usize = 4;
    type Scalar = ScalarPlain<f32>;

    #[inline(always)]
    fn splat(v: f32) -> Self {
        Self(f32x4_splat(v))
    }
    #[inline(always)]
    fn load(src: &[f32; 4]) -> Self {
        Self(ld(src))
    }
    #[inline(always)]
    fn store(self, dst: &mut [f32; 4]) {
        st(dst, self.0)
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Self(f32x4_add(self.0, b.0))
    }
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        Self(f32x4_mul(self.0, b.0))
    }
    #[inline(always)]
    fn mla(self, a: Self, b: Self) -> Self {
        self.add(a.mul(b))
    }
    #[inline(always)]
    fn load_deinterleave(src: &[[f32; 4]; 2]) -> (Self, Self) {
        let (a, b) = (ld(&src[0]), ld(&src[1]));
        (
            Self(i32x4_shuffle::<0, 2, 4, 6>(a, b)),
            Self(i32x4_shuffle::<1, 3, 5, 7>(a, b)),
        )
    }
    #[inline(always)]
    fn store_interleave(a: Self, b: Self, dst: &mut [[f32; 4]; 2]) {
        st(&mut dst[0], i32x4_shuffle::<0, 4, 1, 5>(a.0, b.0));
        st(&mut dst[1], i32x4_shuffle::<2, 6, 3, 7>(a.0, b.0));
    }
}

#[derive(Copy, Clone)]
#[repr(transparent)]
pub(crate) struct WasmF64(v128);

impl SimdVec<f64, 2> for WasmF64 {
    const UNROLL: usize = 4;
    type Scalar = ScalarPlain<f64>;

    #[inline(always)]
    fn splat(v: f64) -> Self {
        Self(f64x2_splat(v))
    }
    #[inline(always)]
    fn load(src: &[f64; 2]) -> Self {
        Self(ld(src))
    }
    #[inline(always)]
    fn store(self, dst: &mut [f64; 2]) {
        st(dst, self.0)
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Self(f64x2_add(self.0, b.0))
    }
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        Self(f64x2_mul(self.0, b.0))
    }
    #[inline(always)]
    fn mla(self, a: Self, b: Self) -> Self {
        self.add(a.mul(b))
    }
    #[inline(always)]
    fn load_deinterleave(src: &[[f64; 2]; 2]) -> (Self, Self) {
        let (a, b) = (ld(&src[0]), ld(&src[1]));
        (
            Self(i64x2_shuffle::<0, 2>(a, b)),
            Self(i64x2_shuffle::<1, 3>(a, b)),
        )
    }
    #[inline(always)]
    fn store_interleave(a: Self, b: Self, dst: &mut [[f64; 2]; 2]) {
        st(&mut dst[0], i64x2_shuffle::<0, 2>(a.0, b.0));
        st(&mut dst[1], i64x2_shuffle::<1, 3>(a.0, b.0));
    }
}

define_poly_kernels!(unsafe wasm_poly_kernels_f32, f32, WasmF32 => 4, ["simd128"]);
define_poly_kernels!(unsafe wasm_poly_kernels_f64, f64, WasmF64 => 2, ["simd128"]);

define_lift_kernels!(unsafe wasm_lift_f32, f32, WasmF32 => 4, ["simd128"]);
define_lift_kernels!(unsafe wasm_lift_f64, f64, WasmF64 => 2, ["simd128"]);
