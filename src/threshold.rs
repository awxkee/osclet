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
//! Shrinkage of detail coefficients and the estimates that drive it.
use crate::err::{OscletError, try_vec};
use std::cmp::Ordering;
use std::ops::{Add, Neg, Sub};

#[cfg(test)]
mod tests;

/// How [`shrink`] treats coefficients whose magnitude exceeds the threshold.
/// All others become zero.
#[derive(Copy, Clone, Debug, Hash, Eq, PartialEq, Ord, PartialOrd)]
pub enum ThresholdRule {
    /// Moves them towards zero by the threshold. Gives smoother results, but
    /// lowers the peaks.
    Soft,
    /// Keeps them unchanged. Preserves peaks, but can leave isolated spikes.
    Hard,
}

/// Applies a threshold to a band of detail coefficients in place.
///
/// Works on the bands of any transform. A threshold that is not greater than
/// zero changes nothing. NaN coefficients stay NaN.
///
/// With orthonormal filters (Daubechies, Symlet, Coiflet) white noise has the
/// same deviation in every band of a DWT, so all levels can share one
/// threshold. For MODWT and SWT prefer [`crate::MoDwtExecutor::shrink`],
/// which accounts for their scaling. For other filters estimate the noise of
/// each band separately with [`noise_sigma`].
///
/// ```
/// use osclet::{
///     BorderMode, DaubechiesFamily, DwtWorkspace, Osclet, ThresholdRule, noise_sigma, shrink,
///     universal_threshold,
/// };
///
/// let signal: Vec<f64> = (0..512).map(|i| (i as f64 * 0.02).sin()).collect();
/// let filter = Osclet::make_daubechies_f64(DaubechiesFamily::Db4, BorderMode::Reflect);
/// let mut workspace = DwtWorkspace::new(filter, 4);
/// let sigma = noise_sigma(&workspace.forward(&signal)?.levels[0].details)?;
/// let threshold = universal_threshold(sigma, signal.len());
/// for level in 0..4 {
///     let (_, details) = workspace.level_mut(level).unwrap();
///     shrink(details, threshold, ThresholdRule::Soft);
/// }
/// let denoised = workspace.inverse()?;
/// assert_eq!(denoised.len(), signal.len());
/// # Ok::<(), osclet::OscletError>(())
/// ```
pub fn shrink<T>(details: &mut [T], threshold: T, rule: ThresholdRule)
where
    T: Copy + Default + PartialOrd + Neg<Output = T> + Add<Output = T> + Sub<Output = T>,
{
    let zero = T::default();
    if threshold.partial_cmp(&zero) != Some(Ordering::Greater) {
        return;
    }
    let low = -threshold;
    // Test for the dead zone first so that NaN falls through to the end.
    match rule {
        ThresholdRule::Soft => {
            for x in details {
                *x = if *x >= low && *x <= threshold {
                    zero
                } else if *x > threshold {
                    *x - threshold
                } else {
                    *x + threshold
                };
            }
        }
        ThresholdRule::Hard => {
            for x in details {
                *x = if *x >= low && *x <= threshold {
                    zero
                } else {
                    *x
                };
            }
        }
    }
}

/// Estimates the standard deviation of white Gaussian noise in a band.
///
/// Uses the median absolute coefficient divided by 0.6745, which a small
/// number of large signal coefficients barely affects. Pass the finest detail
/// band, where noise usually dominates. For MODWT and SWT prefer
/// [`crate::MoDwtExecutor::noise_sigma`].
///
/// Returns [`OscletError::ZeroedBaseSize`] for an empty band.
pub fn noise_sigma<T: Copy + Into<f64>>(details: &[T]) -> Result<f64, OscletError> {
    // Median absolute deviation of the standard normal distribution.
    const NORMAL_MAD: f64 = 0.6744897501960817;

    if details.is_empty() {
        return Err(OscletError::ZeroedBaseSize);
    }
    let mut magnitudes = try_vec![0f64; details.len()];
    for (dst, &x) in magnitudes.iter_mut().zip(details) {
        *dst = x.into().abs();
    }
    let middle = magnitudes.len() / 2;
    let (below, &mut upper, _) = magnitudes.select_nth_unstable_by(middle, f64::total_cmp);
    let median = if details.len() % 2 == 1 {
        upper
    } else {
        // An even length has two middle values, the other one is the largest below.
        let lower = below.iter().copied().max_by(f64::total_cmp);
        lower.map_or(upper, |lower| 0.5 * (lower + upper))
    };
    Ok(median / NORMAL_MAD)
}

/// Universal threshold `sigma * sqrt(2 ln(len))` of Donoho and Johnstone.
///
/// With high probability it exceeds every coefficient that is pure noise of
/// deviation `sigma`. `len` is the length of the original signal.
pub fn universal_threshold(sigma: f64, len: usize) -> f64 {
    sigma * (2. * (len.max(1) as f64).ln()).sqrt()
}
