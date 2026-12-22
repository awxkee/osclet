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
use crate::err::{OscletError, try_vec};
use crate::modwt::MoDwtHandler;
use crate::{BorderMode, MultiDwt, WaveletSample};
use num_traits::AsPrimitive;

#[cfg(test)]
mod tests;

/// Multiresolution analysis: a signal split into one component per scale.
///
/// All components have the length of the signal and are aligned with it in
/// time. Adding every detail and the smooth sample by sample restores it.
///
/// For a sampling rate `fs`, detail level `j` covers roughly the frequencies
/// from `fs / 2^(j + 1)` to `fs / 2^j`, and the smooth everything below.
///
/// ```
/// use osclet::{BorderMode, DaubechiesFamily, Osclet, modwt_max_level};
/// use std::sync::Arc;
///
/// let signal: Vec<f64> = (0..256)
///     .map(|i| 0.01 * i as f64 + (i as f64 * 0.8).sin())
///     .collect();
/// let modwt = Osclet::make_modwt_f64(Arc::new(DaubechiesFamily::Db4), BorderMode::Wrap)?;
/// let levels = modwt_max_level(signal.len(), modwt.filter_length()).min(4);
///
/// // The ends of this signal differ, so mirror it instead of wrapping around.
/// let mra = modwt.mra_mirrored(&signal, levels)?;
/// assert_eq!(mra.details.len(), levels);
/// for (i, x) in signal.iter().enumerate() {
///     let sum = mra.details.iter().map(|d| d[i]).sum::<f64>() + mra.smooth[i];
///     assert!((sum - x).abs() < 1e-9);
/// }
/// # Ok::<(), osclet::OscletError>(())
/// ```
#[derive(Debug, Clone)]
pub struct Mra<T> {
    /// Variation at each scale. The first element is the finest one, level 1.
    pub details: Vec<Vec<T>>,
    /// Trend left after removing the details of every level.
    pub smooth: Vec<T>,
}

impl<T: WaveletSample> MoDwtHandler<T>
where
    f64: AsPrimitive<T>,
{
    /// Inverts a single band with every other band taken as zero. `taps` are
    /// the synthesis taps of its own level, all finer levels are low pass.
    fn component(
        &self,
        band: &[T],
        taps: &[T],
        level: usize,
        tmp: &mut [T],
        mode: BorderMode,
    ) -> Result<Vec<T>, OscletError> {
        let mut output = try_vec![T::default(); band.len()];
        let center = self.synthesis_center();
        // One pass per level, alternating buffers to finish in output.
        let (mut current, mut next) = (output.as_mut_slice(), tmp);
        if level.is_multiple_of(2) {
            std::mem::swap(&mut current, &mut next);
        }
        self.filter(band, current, taps, 1 << (level - 1), center, mode)?;
        for j in (0..level - 1).rev() {
            self.filter(current, next, &self.filters.dec_lo, 1 << j, center, mode)?;
            std::mem::swap(&mut current, &mut next);
        }
        if self.stationary {
            // Every SWT inverse averages two estimates.
            let gain = 0.5f64.powi(level as i32).as_();
            for v in &mut output {
                *v = *v * gain;
            }
        }
        Ok(output)
    }

    pub(super) fn components(
        &self,
        bands: &MultiDwt<T>,
        mode: BorderMode,
    ) -> Result<Mra<T>, OscletError> {
        let Some(deepest) = bands.levels.last() else {
            return Ok(Mra {
                details: Vec::new(),
                smooth: Vec::new(),
            });
        };
        let (depth, n) = (bands.levels.len(), self.checked_length(bands)?);
        let mut tmp = try_vec![T::default(); n];
        let mut details = Vec::with_capacity(depth);
        for (j, band) in bands.levels.iter().enumerate() {
            let taps = &self.filters.dec_hi;
            details.push(self.component(&band.details, taps, j + 1, &mut tmp, mode)?);
        }
        let taps = &self.filters.dec_lo;
        let smooth = self.component(&deepest.approximations, taps, depth, &mut tmp, mode)?;
        Ok(Mra { details, smooth })
    }

    pub(super) fn mirrored_components(
        &self,
        signal: &[T],
        level: usize,
    ) -> Result<Mra<T>, OscletError> {
        let n = signal.len();
        let doubled = n.checked_mul(2).ok_or(OscletError::Overflow)?;
        let mut extended = try_vec![T::default(); doubled];
        let (head, tail) = extended.split_at_mut(n);
        head.copy_from_slice(signal);
        for (dst, &src) in tail.iter_mut().zip(signal.iter().rev()) {
            *dst = src;
        }
        let bands = self.decompose(&extended, level, BorderMode::Wrap)?;
        let mut mra = self.components(&bands, BorderMode::Wrap)?;
        for component in mra.details.iter_mut().chain([&mut mra.smooth]) {
            component.truncate(n);
            component.shrink_to_fit();
        }
        Ok(mra)
    }
}
