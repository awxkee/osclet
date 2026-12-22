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
use crate::err::OscletError;
use crate::modwt::MoDwtHandler;
use crate::threshold::{ThresholdRule, noise_sigma, shrink};
use crate::{MultiDwt, WaveletSample};
use num_traits::AsPrimitive;
use std::ops::Range;

#[cfg(test)]
mod tests;

/// Wavelet variance of one level: how much the signal varies at that scale.
///
/// Values refer to MODWT normalization for both MODWT and SWT, so white noise
/// of variance `v` gives `v / 2^j` at level `j`. The mean is not subtracted,
/// as details have none for signals that the wavelet's vanishing moments
/// reduce to a stationary process.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelVariance {
    /// Mean square of the coefficients that no border influences. `None` if
    /// there are none, which happens above [`crate::modwt_max_level`].
    pub unbiased: Option<f64>,
    /// Mean square of all coefficients. For orthogonal filters with
    /// [`crate::BorderMode::Wrap`], these values and the mean square of the
    /// deepest MODWT approximation add up to the mean square of the signal.
    pub biased: f64,
    /// Number of coefficients behind `unbiased`. Neighbors are correlated,
    /// so about `count / 2^j` of them are independent.
    pub count: usize,
}

/// Sums in double precision over independent lanes, so it can vectorize.
fn sum_of_squares<T: WaveletSample>(x: &[T]) -> f64 {
    const LANES: usize = 8;
    let square = |v: T| -> f64 {
        let v: f64 = v.as_();
        v * v
    };
    let (chunks, tail) = x.as_chunks::<LANES>();
    let mut lanes = [0f64; LANES];
    for chunk in chunks {
        for (sum, &v) in lanes.iter_mut().zip(chunk) {
            *sum += square(v);
        }
    }
    lanes.iter().sum::<f64>() + tail.iter().map(|&v| square(v)).sum::<f64>()
}

impl<T: WaveletSample> MoDwtHandler<T>
where
    f64: AsPrimitive<T>,
{
    /// Coefficients of a level that only read samples inside the signal.
    fn interior(&self, level: usize, n: usize) -> Range<usize> {
        let taps = self.filters.rec_lo.len();
        let dilation = u32::try_from(level)
            .ok()
            .and_then(|level| 1usize.checked_shl(level))
            .map_or(usize::MAX, |v| v - 1);
        let center = self.analysis_center();
        let start = dilation.saturating_mul(center).min(n);
        let end = n.saturating_sub(dilation.saturating_mul(taps - 1 - center));
        start..end.max(start)
    }

    /// Variance of a detail coefficient at `level` for white noise of
    /// variance one in the signal.
    fn noise_variance(&self, level: usize) -> f64 {
        if self.stationary {
            1.
        } else {
            0.5f64.powi(level as i32)
        }
    }

    pub(super) fn level_variances(
        &self,
        bands: &MultiDwt<T>,
    ) -> Result<Vec<LevelVariance>, OscletError> {
        let n = self.checked_length(bands)?;
        let variances = bands.levels.iter().enumerate().map(|(j, band)| {
            let level = j + 1;
            // SWT coefficients are larger by 2^(level / 2).
            let scale = 0.5f64.powi(level as i32) / self.noise_variance(level);
            let inside = &band.details[self.interior(level, n)];
            LevelVariance {
                unbiased: (!inside.is_empty())
                    .then(|| scale * sum_of_squares(inside) / inside.len() as f64),
                biased: scale * sum_of_squares(&band.details) / n as f64,
                count: inside.len(),
            }
        });
        Ok(variances.collect())
    }

    pub(super) fn signal_noise_sigma(&self, bands: &MultiDwt<T>) -> Result<f64, OscletError> {
        self.checked_length(bands)?;
        let finest = bands.levels.first().ok_or(OscletError::ZeroedBaseSize)?;
        Ok(noise_sigma(&finest.details)? / self.noise_variance(1).sqrt())
    }

    pub(super) fn shrink_details(
        &self,
        bands: &mut MultiDwt<T>,
        threshold: T,
        rule: ThresholdRule,
    ) -> Result<(), OscletError> {
        self.checked_length(bands)?;
        for (j, band) in bands.levels.iter_mut().enumerate() {
            let gain: T = self.noise_variance(j + 1).sqrt().as_();
            shrink(&mut band.details, threshold * gain, rule);
        }
        Ok(())
    }
}
