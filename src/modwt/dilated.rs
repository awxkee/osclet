/*
 * Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1.  Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2.  Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3.  Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
//! Convolution with a dilated filter. Keep the taps compact and shift the
//! input by a multiple of the stride instead of inserting zeros between taps.
use crate::border_mode::border_index;
use crate::simd::{PortableScalar, SimdVec};
use crate::{BorderMode, WaveletSample};

/// `acc + x * c` with the rounding of the scalar flavor `M`.
#[inline(always)]
fn mla<T: WaveletSample, M: SimdVec<T, 1>>(x: T, c: T, acc: T) -> T {
    M::splat(acc).mla(M::splat(x), M::splat(c)).last()
}

#[inline(always)]
fn accumulate<T: WaveletSample, M: SimdVec<T, 1>>(
    src: impl Iterator<Item = T>,
    dst: &mut [T],
    c: T,
    first: bool,
) {
    if first {
        for (out, x) in dst.iter_mut().zip(src) {
            *out = x * c;
        }
    } else {
        for (out, x) in dst.iter_mut().zip(src) {
            *out = mla::<T, M>(x, c, *out);
        }
    }
}

/// Resolve the border once per forward, backward or constant run.
#[inline(always)]
fn edge_run<T: WaveletSample, M: SimdVec<T, 1>>(
    input: &[T],
    output: &mut [T],
    pos: isize,
    mode: BorderMode,
    c: T,
    first: bool,
) -> usize {
    let n = input.len();
    let outside = pos as usize >= n;
    let mapped = border_index(mode, pos, n as isize);
    if outside && matches!(mode, BorderMode::Clamp | BorderMode::Zeros) {
        let len = if pos < 0 {
            output.len().min((-pos) as usize)
        } else {
            output.len()
        };
        let x = mapped.map_or(T::default(), |i| input[i]);
        accumulate::<T, M>(std::iter::repeat(x), &mut output[..len], c, first);
        return len;
    }

    // Only zero padding can lack a source index. Reflections can repeat
    // an endpoint, so stop on the first copy before changing direction.
    let i = mapped.unwrap();
    if outside && (i == 0 || border_index(mode, pos + 1, n as isize).unwrap() < i) {
        let len = output.len().min(i + 1);
        accumulate::<T, M>(
            input[..=i].iter().rev().copied(),
            &mut output[..len],
            c,
            first,
        );
        len
    } else {
        let len = output.len().min(n - i);
        accumulate::<T, M>(input[i..].iter().copied(), &mut output[..len], c, first);
        len
    }
}

/// Filter the edges of nonperiodic signals one tap at a time.
#[inline(always)]
fn edges<T: WaveletSample, M: SimdVec<T, 1>>(
    input: &[T],
    output: &mut [T],
    taps: &[T],
    stride: usize,
    origin: isize,
    mode: BorderMode,
) {
    debug_assert_ne!(mode, BorderMode::Wrap);
    for (k, &c) in taps.iter().enumerate() {
        let mut pos = origin + (k * stride) as isize;
        let mut rest = &mut *output;
        while !rest.is_empty() {
            let count = edge_run::<T, M>(input, rest, pos, mode, c, k == 0);
            rest = &mut rest[count..];
            pos += count as isize;
        }
    }
}

/// Split a periodic convolution wherever a tap wraps. Within each run every
/// tap is contiguous, so LLVM can vectorize over output positions. For other
/// border modes the caller supplies just the interior, which is a single run.
#[inline(always)]
fn block<T: WaveletSample, M: SimdVec<T, 1>, const K: usize>(
    input: &[T],
    mut output: &mut [T],
    taps: &[T; K],
    stride: usize,
    origin: isize,
    first: bool,
) {
    let n = input.len();
    let mut pos = [0; K];
    for (k, p) in pos.iter_mut().enumerate() {
        *p = (origin + (k * stride) as isize).rem_euclid(n as isize) as usize;
    }
    while !output.is_empty() {
        let count = output.len().min(n - pos.iter().max().unwrap());
        let (run, rest) = output.split_at_mut(count);
        let mut rows = [input; K];
        for (row, p) in rows.iter_mut().zip(&mut pos) {
            *row = &input[*p..*p + count];
            *p += count;
            if *p == n {
                *p = 0;
            }
        }
        // Branch outside the sample loop so both paths can vectorize.
        let finish = |i: usize, mut sum: T| {
            for k in 1..K {
                sum = mla::<T, M>(rows[k][i], taps[k], sum);
            }
            sum
        };
        if first {
            for (i, dst) in run.iter_mut().enumerate() {
                *dst = finish(i, rows[0][i] * taps[0]);
            }
        } else {
            for (i, dst) in run.iter_mut().enumerate() {
                *dst = finish(i, mla::<T, M>(rows[0][i], taps[0], *dst));
            }
        }
        output = rest;
    }
}

/// Tap k reads input[i + (k - center) * stride]. The caller has checked
/// the largest offset before writing any output.
///
/// Everything below inlines into the kernel's entry point, so LLVM vectorizes
/// the loops with the target features enabled there.
#[inline(always)]
pub(crate) fn convolve<T: WaveletSample, M: SimdVec<T, 1>>(
    input: &[T],
    output: &mut [T],
    taps: &[T],
    stride: usize,
    center: usize,
    mode: BorderMode,
) {
    let n = input.len();
    debug_assert_eq!(n, output.len());
    let left = center * stride;
    let origin = -(left as isize);
    let span = (taps.len() - 1) * stride;
    let (middle, origin) = if mode == BorderMode::Wrap {
        // For short runs it costs less to split each shifted signal once
        // than to prepare the whole block at every wrap.
        if n < 16 * taps.len().min(8) {
            for (k, &c) in taps.iter().enumerate() {
                let offset = origin + (k * stride) as isize;
                let (head, tail) = input.split_at(offset.rem_euclid(n as isize) as usize);
                let (a, b) = output.split_at_mut(tail.len());
                accumulate::<T, M>(tail.iter().copied(), a, c, k == 0);
                accumulate::<T, M>(head.iter().copied(), b, c, k == 0);
            }
            return;
        }
        (output, origin)
    } else {
        if n <= span {
            return edges::<T, M>(input, output, taps, stride, origin, mode);
        }
        let (prefix, rest) = output.split_at_mut(left);
        let (middle, suffix) = rest.split_at_mut(n - span);
        if !prefix.is_empty() {
            edges::<T, M>(input, prefix, taps, stride, origin, mode);
        }
        if !suffix.is_empty() {
            edges::<T, M>(input, suffix, taps, stride, (n - span) as isize, mode);
        }
        (middle, 0)
    };

    // Keep each partial sum in registers across up to eight taps, preserving
    // accumulation order for longer filters. Wavelets have even length.
    for (j, chunk) in taps.chunks(8).enumerate() {
        let start = origin + (j * 8 * stride) as isize;
        macro_rules! apply {
            ($k:literal) => {
                block::<T, M, $k>(
                    input,
                    middle,
                    chunk.try_into().unwrap(),
                    stride,
                    start,
                    j == 0,
                )
            };
        }
        match chunk.len() {
            2 => apply!(2),
            4 => apply!(4),
            6 => apply!(6),
            8 => apply!(8),
            _ => unreachable!(),
        }
    }
}

type ConvolveFn<T> = unsafe fn(&[T], &mut [T], &[T], usize, usize, BorderMode);

/// [`convolve`] compiled for the best instruction set of this CPU.
pub(crate) struct DilatedKernel<T>(ConvolveFn<T>);

impl<T> DilatedKernel<T> {
    /// # Safety
    /// The CPU must support every target feature the kernel is compiled with.
    pub(crate) unsafe fn new(convolve: ConvolveFn<T>) -> Self {
        Self(convolve)
    }

    pub(crate) fn convolve(
        &self,
        input: &[T],
        output: &mut [T],
        taps: &[T],
        stride: usize,
        center: usize,
        mode: BorderMode,
    ) {
        // SAFETY: the kernel was selected for features this CPU supports.
        unsafe { self.0(input, output, taps, stride, center, mode) }
    }
}

/// Generates a [`DilatedKernel`] constructor with fused multiply-adds for a
/// backend that provides them under the given target features.
#[allow(unused_macros)]
macro_rules! define_dilated_kernel {
    (unsafe $name: ident, $s: ty, [$($feature: literal),+]) => {
        /// # Safety
        /// The CPU must support the kernel's target features.
        pub(crate) unsafe fn $name() -> crate::modwt::dilated::DilatedKernel<$s> {
            use crate::BorderMode;
            use crate::modwt::dilated::{DilatedKernel, convolve};
            use crate::simd::ScalarFma;

            $(#[target_feature(enable = $feature)])+
            fn kernel(
                input: &[$s],
                output: &mut [$s],
                taps: &[$s],
                stride: usize,
                center: usize,
                mode: BorderMode,
            ) {
                convolve::<$s, ScalarFma<$s>>(input, output, taps, stride, center, mode)
            }

            // SAFETY: forwarded to the caller of this constructor.
            unsafe { DilatedKernel::new(kernel) }
        }
    };
}

#[allow(unused_imports)]
pub(crate) use define_dilated_kernel;

pub(crate) trait DilatedKernelProvider: Sized {
    fn dilated_kernel() -> DilatedKernel<Self>;
}

macro_rules! provide_dilated_kernel {
    ($s: ty, $avx: ident) => {
        impl DilatedKernelProvider for $s {
            fn dilated_kernel() -> DilatedKernel<$s> {
                #[cfg(all(target_arch = "x86_64", feature = "avx"))]
                {
                    if crate::factory::has_valid_avx() {
                        // SAFETY: AVX2 and FMA were detected just above.
                        return unsafe { crate::avx::$avx() };
                    }
                }
                // LLVM vectorizes the kernel well with baseline NEON or SSE2.
                // SAFETY: needs no target features.
                unsafe { DilatedKernel::new(convolve::<$s, PortableScalar<$s>>) }
            }
        }
    };
}

provide_dilated_kernel!(f32, avx_dilated_f32);
provide_dilated_kernel!(f64, avx_dilated_f64);
