/*
 * // Copyright (c) Radzivon Bartoshyk 10/2025. All rights reserved.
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
use crate::WaveletSample;
use crate::err::{OscletError, try_vec};
use num_traits::AsPrimitive;

/// Computes the length of the **approximation/detail coefficients** after a single-level
/// discrete wavelet transform (DWT) on a 1D signal.
///
/// # Parameters
/// - `len`: Length of the input signal.
/// - `filter_length`: Length of the wavelet filter (number of taps).
///
/// # Returns
/// The number of coefficients in the resulting approximation or detail vector.
#[inline]
pub fn dwt_length(len: usize, filter_length: usize) -> usize {
    (len + filter_length - 1) / 2
}

/// Computes the length of the **reconstructed signal** from approximation coefficients
/// during the inverse discrete wavelet transform (IDWT).
///
/// # Parameters
/// - `approx_length`: Length of the approximation coefficients (after DWT).
/// - `filter_length`: Length of the wavelet filter (number of taps).
#[inline]
pub fn idwt_length(approx_length: usize, filter_length: usize) -> usize {
    2 * approx_length - (filter_length - 2)
}

/// Deepest MODWT or SWT level whose dilated filter still fits in the signal.
///
/// Deeper levels can be computed, but every coefficient is then affected by
/// the borders. Returns zero if even the first level does not fit.
///
/// # Parameters
/// - `len`: Length of the input signal.
/// - `filter_length`: Length of the wavelet filter before dilation.
#[inline]
pub fn modwt_max_level(len: usize, filter_length: usize) -> usize {
    if filter_length < 2 || len < filter_length {
        return 0;
    }
    // Largest j with (2^j - 1) * (filter_length - 1) + 1 <= len.
    ((len - 1) / (filter_length - 1) + 1).ilog2() as usize
}

/// Number of samples at each end of an [`Mra`](crate::Mra) component of the
/// given level that depend on how the signal is continued past its borders.
///
/// The smooth has the range of the deepest level. The result can exceed the
/// signal length, in which case every sample is affected.
///
/// # Parameters
/// - `level`: Level of the component, starting at one.
/// - `filter_length`: Length of the wavelet filter before dilation.
#[inline]
pub fn modwt_border_length(level: usize, filter_length: usize) -> usize {
    let dilation = u32::try_from(level.max(1))
        .ok()
        .and_then(|level| 1usize.checked_shl(level))
        .map_or(usize::MAX, |v| v - 1);
    dilation.saturating_mul(filter_length.saturating_sub(1))
}

pub(crate) fn low_pass_to_high<T: WaveletSample>(pass: &[T]) -> Vec<T>
where
    f64: AsPrimitive<T>,
{
    let low_pass_length = pass.len();
    let mut g = vec![T::default(); pass.len()];

    for (n, dst) in g.iter_mut().enumerate() {
        *dst = if n % 2 == 0 {
            1.0f64.as_()
        } else {
            (-1.0f64).as_()
        } * pass[low_pass_length - 1 - n];
    }
    g
}

pub(crate) struct Wavelet<T> {
    pub(crate) dec_lo: Vec<T>,
    pub(crate) dec_hi: Vec<T>,
    pub(crate) rec_lo: Vec<T>,
    pub(crate) rec_hi: Vec<T>,
}

pub(crate) fn fill_wavelet<T: WaveletSample>(src: &[T]) -> Result<Wavelet<T>, OscletError> {
    let rec_len = src.len();
    let dec_len = src.len();

    let mut w_rec_lo = try_vec![T::default(); rec_len];
    let mut w_rec_hi = try_vec![T::default(); rec_len];
    let mut w_dec_lo = try_vec![T::default(); dec_len];
    let mut w_dec_hi = try_vec![T::default(); dec_len];

    for (i, (((rec_lo, rec_hi), dec_lo), dec_hi)) in w_rec_lo
        .iter_mut()
        .zip(w_rec_hi.iter_mut())
        .zip(w_dec_lo.iter_mut())
        .zip(w_dec_hi.iter_mut())
        .enumerate()
    {
        let rev_i = dec_len - 1 - i;

        *rec_lo = src[i];
        *dec_lo = src[rev_i];

        *rec_hi = if i % 2 == 1 { -src[rev_i] } else { src[rev_i] };
        *dec_hi = if rev_i % 2 == 1 { -src[i] } else { src[i] };
    }

    Ok(Wavelet {
        dec_lo: w_dec_lo,
        dec_hi: w_dec_hi,
        rec_hi: w_rec_hi,
        rec_lo: w_rec_lo,
    })
}
