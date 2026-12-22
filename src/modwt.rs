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
use crate::completed::CompletedDwtExecutor;
use crate::convolve1d::Convolve1d;
use crate::err::{OscletError, try_vec};
use crate::modwt::dilated::DilatedKernel;
use crate::threshold::ThresholdRule;
use crate::util::Wavelet;
use crate::{
    BorderMode, Dwt, DwtExecutor, DwtForwardExecutor, DwtInverseExecutor, DwtRef, DwtSize,
    IncompleteDwtExecutor, MultiDwt, WaveletSample,
};
use num_traits::AsPrimitive;
use std::sync::Arc;

/// Trait for performing **Maximal Overlap Discrete Wavelet Transform (MODWT)**
/// and **Stationary Wavelet Transform (SWT)** on 1D signals.
///
/// Both transforms keep every band at the input length. Levels start at
/// one, with zero accepted as an alias for one. Each successive level
/// doubles the spacing between filter taps.
///
/// Use [`Self::multi_dwt`] and [`Self::multi_idwt`] to edit or reconstruct
/// a full decomposition. With orthogonal filters, [`BorderMode::Wrap`]
/// supports perfect reconstruction up to floating-point roundoff.
pub trait MoDwtExecutor<T> {
    /// Decomposes the original signal through `level` and writes only the
    /// final approximation and details. Both buffers must match `input.len()`.
    ///
    /// Level one needs no allocation. Higher levels reuse one temporary
    /// signal buffer and skip computing intermediate detail bands.
    fn dwt_execute(
        &self,
        input: &[T],
        approximation: &mut [T],
        details: &mut [T],
        level: usize,
    ) -> Result<(), OscletError>;

    /// Allocates the output buffers and returns the final pair of bands
    /// computed by [`Self::dwt_execute`].
    fn dwt(&self, input: &[T], level: usize) -> Result<Dwt<T>, OscletError>;

    /// Returns the approximation and details for each level in ascending
    /// order, starting with level one.
    fn multi_dwt(&self, input: &[T], level: usize) -> Result<MultiDwt<T>, OscletError>;

    /// Reconstructs one MODWT/SWT level into `output` without allocating.
    /// The two input bands and `output` must have equal length. The scratch
    /// buffer must hold at least `output.len()` samples.
    ///
    /// Level one produces the reconstructed signal. Higher levels produce
    /// the approximation for the preceding level.
    fn idwt_execute(
        &self,
        input: &DwtRef<'_, T>,
        output: &mut [T],
        scratch: &mut [T],
        level: usize,
    ) -> Result<(), OscletError>;

    /// Allocates output and scratch buffers and reconstructs a single pair
    /// at `level`, as in [`Self::idwt_execute`]. Use [`Self::multi_idwt`]
    /// for a full reconstruction from multiple levels.
    fn idwt(&self, input: &DwtRef<'_, T>, level: usize) -> Result<Vec<T>, OscletError>;

    /// Reconstructs a full signal from the deepest approximation and the
    /// details at every level. Intermediate approximations are recomputed
    /// so that edits to deeper bands propagate to the final result.
    /// All stored bands must have the same length.
    fn multi_idwt(&self, input: &MultiDwt<T>) -> Result<Vec<T>, OscletError>;

    /// Splits a decomposition into one signal per scale, as in [`Mra`].
    ///
    /// The components always add up to [`Self::multi_idwt`] of the same bands.
    /// With orthogonal filters and [`BorderMode::Wrap`] that is the original
    /// signal; with other modes it differs near the borders, see
    /// [`Self::mra_mirrored`]. Bands may be edited first, for example to look
    /// at the components of a denoised signal. Stored approximations other
    /// than the deepest are ignored.
    fn mra(&self, bands: &MultiDwt<T>) -> Result<Mra<T>, OscletError>;

    /// Decomposes `signal` and splits it into one signal per scale without
    /// the jump that [`BorderMode::Wrap`] makes between its two ends.
    ///
    /// The signal is followed by its mirror image and that double length is
    /// treated as periodic, whatever border mode this executor has. With
    /// orthogonal filters the components add up to `signal` exactly, up to
    /// roundoff. This takes about twice the time and memory of [`Self::mra`].
    fn mra_mirrored(&self, signal: &[T], level: usize) -> Result<Mra<T>, OscletError>;

    /// Wavelet variance of every level, finest first. It shows which scales
    /// hold the variation of the signal.
    fn variance(&self, bands: &MultiDwt<T>) -> Result<Vec<LevelVariance>, OscletError>;

    /// Estimates the standard deviation of white Gaussian noise in the signal
    /// from the finest details, see [`noise_sigma`](crate::noise_sigma).
    fn noise_sigma(&self, bands: &MultiDwt<T>) -> Result<f64, OscletError>;

    /// Applies a threshold to the details of every level in place, see
    /// [`shrink`](crate::shrink). [`Self::multi_idwt`] then gives the denoised
    /// signal and [`Self::mra`] its components.
    ///
    /// `threshold` is in units of the signal, such as
    /// [`universal_threshold`](crate::universal_threshold) of
    /// [`Self::noise_sigma`]. It is scaled to the noise each level holds, so
    /// MODWT and SWT give the same result.
    ///
    /// ```
    /// use osclet::{BorderMode, DaubechiesFamily, Osclet, ThresholdRule, universal_threshold};
    /// use std::sync::Arc;
    ///
    /// let signal: Vec<f64> = (0..512).map(|i| (i as f64 * 0.02).sin()).collect();
    /// let modwt = Osclet::make_modwt_f64(Arc::new(DaubechiesFamily::Db4), BorderMode::Wrap)?;
    /// let mut bands = modwt.multi_dwt(&signal, 4)?;
    /// let threshold = universal_threshold(modwt.noise_sigma(&bands)?, signal.len());
    /// modwt.shrink(&mut bands, threshold, ThresholdRule::Soft)?;
    /// let denoised = modwt.multi_idwt(&bands)?;
    /// assert_eq!(denoised.len(), signal.len());
    /// # Ok::<(), osclet::OscletError>(())
    /// ```
    fn shrink(
        &self,
        bands: &mut MultiDwt<T>,
        threshold: T,
        rule: ThresholdRule,
    ) -> Result<(), OscletError>;

    /// Returns the number of filter coefficients before dilation.
    fn filter_length(&self) -> usize;

    /// Exposes level one through the [`DwtExecutor`] interface. Both bands
    /// retain the full input length.
    fn to_dwt(self: Arc<Self>) -> Arc<dyn DwtExecutor<T> + Send + Sync>;
}

pub(crate) mod dilated;
mod mra;
mod variance;
pub use mra::Mra;
pub use variance::LevelVariance;
#[cfg(test)]
mod reference;

pub(crate) struct MoDwtHandler<T> {
    filters: Wavelet<T>,
    convolution: Box<dyn Convolve1d<T> + Send + Sync>,
    dilated: DilatedKernel<T>,
    border_mode: BorderMode,
    stationary: bool,
}

impl<T: WaveletSample> MoDwtHandler<T> {
    pub(crate) fn new(mut filters: Wavelet<T>, border_mode: BorderMode) -> Self {
        for filter in [
            &mut filters.dec_lo,
            &mut filters.dec_hi,
            &mut filters.rec_lo,
            &mut filters.rec_hi,
        ] {
            for c in filter {
                *c = *c * T::FRAC_SQRT2;
            }
        }
        Self {
            stationary: false,
            ..Self::new_stationary(filters, border_mode)
        }
    }

    pub(crate) fn new_stationary(filters: Wavelet<T>, border_mode: BorderMode) -> Self {
        Self {
            filters,
            convolution: T::make_convolution_1d(border_mode),
            dilated: T::dilated_kernel(),
            border_mode,
            stationary: true,
        }
    }

    /// Check the largest offset up front, including the output position.
    fn stride(&self, level: usize, n: usize) -> Result<usize, OscletError> {
        let shift = u32::try_from(level.saturating_sub(1)).map_err(|_| OscletError::Overflow)?;
        let stride = 1usize.checked_shl(shift).ok_or(OscletError::Overflow)?;
        if stride > (isize::MAX as usize - n) / (self.filters.dec_lo.len() - 1) {
            return Err(OscletError::Overflow);
        }
        Ok(stride)
    }

    fn filter(
        &self,
        input: &[T],
        output: &mut [T],
        taps: &[T],
        stride: usize,
        center: usize,
        mode: BorderMode,
    ) -> Result<(), OscletError> {
        // Retain the specialized dense kernels when they need no padding buffer.
        if stride == 1 && input.len() > taps.len() && mode == self.border_mode {
            let offset = (taps.len() / 2) as isize - 1 - center as isize;
            let size = self
                .convolution
                .scratch_size(input.len(), taps.len(), offset);
            if size == 0 {
                return self
                    .convolution
                    .convolve(input, output, &mut [], taps, offset);
            }
        }
        self.dilated
            .convolve(input, output, taps, stride, center, mode);
        Ok(())
    }

    // Analysis visits the decomposition taps in reverse order, already
    // available as rec_lo and rec_hi. SWT shifts both bands by half a filter.
    fn analyze(
        &self,
        input: &[T],
        approx: &mut [T],
        details: Option<&mut [T]>,
        stride: usize,
        mode: BorderMode,
    ) -> Result<(), OscletError> {
        let center = self.analysis_center();
        self.filter(input, approx, &self.filters.rec_lo, stride, center, mode)?;
        if let Some(d) = details {
            self.filter(input, d, &self.filters.rec_hi, stride, center, mode)?;
        }
        Ok(())
    }

    fn analysis_center(&self) -> usize {
        let n = self.filters.rec_lo.len();
        if self.stationary { n / 2 - 1 } else { n - 1 }
    }

    fn synthesis_center(&self) -> usize {
        if self.stationary {
            self.filters.dec_lo.len() / 2
        } else {
            0
        }
    }

    fn decompose(
        &self,
        input: &[T],
        level: usize,
        mode: BorderMode,
    ) -> Result<MultiDwt<T>, OscletError> {
        if input.is_empty() {
            return Err(OscletError::ZeroedBaseSize);
        }
        self.stride(level, input.len())?;
        let mut levels: Vec<Dwt<T>> = Vec::with_capacity(level.max(1));
        for j in 0..level.max(1) {
            let src = levels.last().map_or(input, |prev| &prev.approximations);
            let mut approximations = try_vec![T::default(); input.len()];
            let mut details = try_vec![T::default(); input.len()];
            self.analyze(src, &mut approximations, Some(&mut details), 1 << j, mode)?;
            levels.push(Dwt {
                approximations,
                details,
            });
        }
        Ok(MultiDwt { levels })
    }

    /// Checks that all bands have the same length and the dilation fits.
    /// Returns that length, or zero without any levels.
    fn checked_length(&self, bands: &MultiDwt<T>) -> Result<usize, OscletError> {
        let Some(deepest) = bands.levels.last() else {
            return Ok(0);
        };
        let n = deepest.approximations.len();
        if n == 0 {
            return Err(OscletError::ZeroedBaseSize);
        }
        self.stride(bands.levels.len(), n)?;
        for band in &bands.levels {
            if band.approximations.len() != band.details.len() {
                return Err(OscletError::ApproxDetailsNotMatches(
                    band.approximations.len(),
                    band.details.len(),
                ));
            }
            if band.approximations.len() != n {
                return Err(OscletError::ApproxSizeNotMatches(
                    band.approximations.len(),
                    n,
                ));
            }
        }
        Ok(n)
    }
}

impl<T: WaveletSample> MoDwtExecutor<T> for MoDwtHandler<T>
where
    f64: AsPrimitive<T>,
{
    fn dwt_execute(
        &self,
        input: &[T],
        approximation: &mut [T],
        detail: &mut [T],
        level: usize,
    ) -> Result<(), OscletError> {
        if input.is_empty() {
            return Err(OscletError::ZeroedBaseSize);
        }

        if input.len() != approximation.len() {
            return Err(OscletError::ApproxDetailsNotMatches(
                input.len(),
                approximation.len(),
            ));
        }

        if approximation.len() != detail.len() {
            return Err(OscletError::ApproxDetailsNotMatches(
                input.len(),
                detail.len(),
            ));
        }

        let stride = self.stride(level, input.len())?;
        if stride == 1 {
            return self.analyze(input, approximation, Some(detail), stride, self.border_mode);
        }

        // Only the last stage needs details. Alternate the approximation
        // buffer with one temporary, ending just before the last stage in tmp.
        let mut tmp = try_vec![T::default(); input.len()];
        let (mut current, mut next) = (tmp.as_mut_slice(), &mut *approximation);
        if level % 2 == 1 {
            std::mem::swap(&mut current, &mut next);
        }
        self.analyze(input, current, None, 1, self.border_mode)?;
        for j in 1..level - 1 {
            self.analyze(current, next, None, 1 << j, self.border_mode)?;
            std::mem::swap(&mut current, &mut next);
        }
        self.analyze(&tmp, approximation, Some(detail), stride, self.border_mode)
    }

    fn dwt(&self, input: &[T], level: usize) -> Result<Dwt<T>, OscletError> {
        let mut approx = try_vec![T::default(); input.len()];
        let mut details = try_vec![T::default(); input.len()];
        self.dwt_execute(input, &mut approx, &mut details, level)?;
        Ok(Dwt {
            approximations: approx,
            details,
        })
    }

    fn multi_dwt(&self, input: &[T], level: usize) -> Result<MultiDwt<T>, OscletError> {
        self.decompose(input, level, self.border_mode)
    }

    fn idwt_execute(
        &self,
        input: &DwtRef<'_, T>,
        output: &mut [T],
        scratch: &mut [T],
        level: usize,
    ) -> Result<(), OscletError> {
        if input.details.is_empty() || input.approximations.is_empty() {
            return Err(OscletError::ZeroedBaseSize);
        }

        if input.details.len() != input.approximations.len() {
            return Err(OscletError::ApproxDetailsNotMatches(
                input.approximations.len(),
                input.details.len(),
            ));
        }

        if input.details.len() != output.len() {
            return Err(OscletError::OutputSizeIsNotValid(
                input.details.len(),
                output.len(),
            ));
        }

        if scratch.len() < output.len() {
            return Err(OscletError::ScratchSize(output.len(), scratch.len()));
        }

        let stride = self.stride(level, output.len())?;
        let center = self.synthesis_center();
        let scratch = &mut scratch[..output.len()];
        self.filter(
            input.approximations,
            output,
            &self.filters.dec_lo,
            stride,
            center,
            self.border_mode,
        )?;
        self.filter(
            input.details,
            scratch,
            &self.filters.dec_hi,
            stride,
            center,
            self.border_mode,
        )?;
        if self.stationary {
            for (dst, &src) in output.iter_mut().zip(scratch.iter()) {
                *dst = (*dst + src) * 0.5f64.as_();
            }
        } else {
            for (dst, &src) in output.iter_mut().zip(scratch.iter()) {
                *dst = *dst + src;
            }
        }
        Ok(())
    }

    fn idwt(&self, input: &DwtRef<'_, T>, level: usize) -> Result<Vec<T>, OscletError> {
        if input.details.len() != input.approximations.len() {
            return Err(OscletError::ApproxDetailsNotMatches(
                input.approximations.len(),
                input.details.len(),
            ));
        }
        let mut output = try_vec![T::default(); input.details.len()];
        let mut scratch = try_vec![T::default(); output.len()];
        self.idwt_execute(input, &mut output, &mut scratch, level)?;
        Ok(output)
    }

    fn multi_idwt(&self, input: &MultiDwt<T>) -> Result<Vec<T>, OscletError> {
        let Some((deepest, rest)) = input.levels.split_last() else {
            return Ok(Vec::new());
        };
        let n = self.checked_length(input)?;
        let mut current = try_vec![T::default(); n];
        let mut scratch = try_vec![T::default(); n];
        self.idwt_execute(
            &deepest.to_ref(),
            &mut current,
            &mut scratch,
            input.levels.len(),
        )?;
        if !rest.is_empty() {
            let mut next = try_vec![T::default(); n];
            for (j, band) in rest.iter().enumerate().rev() {
                // Each step reconstructs the next finer approximation. The
                // stored intermediate approximations predate any band edits.
                let pair = DwtRef {
                    approximations: &current,
                    details: &band.details,
                };
                self.idwt_execute(&pair, &mut next, &mut scratch, j + 1)?;
                std::mem::swap(&mut current, &mut next);
            }
        }
        Ok(current)
    }

    fn mra(&self, bands: &MultiDwt<T>) -> Result<Mra<T>, OscletError> {
        self.components(bands, self.border_mode)
    }

    fn mra_mirrored(&self, signal: &[T], level: usize) -> Result<Mra<T>, OscletError> {
        self.mirrored_components(signal, level)
    }

    fn variance(&self, bands: &MultiDwt<T>) -> Result<Vec<LevelVariance>, OscletError> {
        self.level_variances(bands)
    }

    fn noise_sigma(&self, bands: &MultiDwt<T>) -> Result<f64, OscletError> {
        self.signal_noise_sigma(bands)
    }

    fn shrink(
        &self,
        bands: &mut MultiDwt<T>,
        threshold: T,
        rule: ThresholdRule,
    ) -> Result<(), OscletError> {
        self.shrink_details(bands, threshold, rule)
    }

    fn filter_length(&self) -> usize {
        self.filters.dec_lo.len()
    }

    fn to_dwt(self: Arc<Self>) -> Arc<dyn DwtExecutor<T> + Send + Sync> {
        Arc::new(CompletedDwtExecutor::new(self.clone()))
    }
}

impl<T: WaveletSample> DwtForwardExecutor<T> for MoDwtHandler<T>
where
    f64: AsPrimitive<T>,
{
    fn execute_forward(
        &self,
        input: &[T],
        approx: &mut [T],
        details: &mut [T],
    ) -> Result<(), OscletError> {
        self.dwt_execute(input, approx, details, 1)
    }

    fn execute_forward_with_scratch(
        &self,
        input: &[T],
        approx: &mut [T],
        details: &mut [T],
        _: &mut [T],
    ) -> Result<(), OscletError> {
        self.dwt_execute(input, approx, details, 1)
    }

    fn required_scratch_size(&self, _: usize) -> usize {
        0
    }

    fn dwt_size(&self, input_length: usize) -> DwtSize {
        DwtSize {
            approx_length: input_length,
            details_length: input_length,
        }
    }
}

impl<T: WaveletSample> DwtInverseExecutor<T> for MoDwtHandler<T>
where
    f64: AsPrimitive<T>,
{
    fn execute_inverse(
        &self,
        approx: &[T],
        details: &[T],
        output: &mut [T],
    ) -> Result<(), OscletError> {
        let mut scratch = try_vec![T::default(); output.len()];
        self.idwt_execute(
            &DwtRef {
                approximations: approx,
                details,
            },
            output,
            &mut scratch,
            1,
        )
    }

    fn idwt_size(&self, input_length: DwtSize) -> usize {
        input_length.details_length.max(input_length.approx_length)
    }
}

impl<T: WaveletSample> IncompleteDwtExecutor<T> for MoDwtHandler<T>
where
    f64: AsPrimitive<T>,
{
    fn filter_length(&self) -> usize {
        self.filters.dec_hi.len()
    }
}

pub(crate) trait Sqrt2Provider<T> {
    const FRAC_SQRT2: T;
}

impl Sqrt2Provider<f32> for f32 {
    const FRAC_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
}

impl Sqrt2Provider<f64> for f64 {
    const FRAC_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::fill_wavelet;
    use crate::{BorderMode, DaubechiesFamily, WaveletFilterProvider};
    #[cfg(all(target_arch = "wasm32", feature = "wasm"))]
    use wasm_bindgen_test::wasm_bindgen_test;

    #[test]
    fn test_modwt() {
        const R: [f64; 16] = [
            0.2933012701892219,
            -0.34330127018922196,
            -0.11895825622994272,
            0.0,
            1.0245190528383288,
            -0.06698729810778081,
            -0.0915063509461096,
            -0.6830127018922193,
            -0.3196152422706633,
            -0.9586696879329399,
            2.5532849302036027,
            -2.0158493649053892,
            1.0346315822562817,
            1.6369546181365429,
            -1.2256569860407205,
            -0.7191342951089922,
        ];

        const G: [f64; 16] = [
            0.6151923788646684,
            0.9151923788646683,
            1.0779328524455039,
            1.6339745962155612,
            2.90849364905389,
            3.6160254037844384,
            2.707531754730548,
            1.1830127018922192,
            0.2803847577293368,
            0.3770998275257337,
            2.571715069796397,
            4.45915063509461,
            4.177932852445504,
            5.374519052838329,
            5.310816684934151,
            2.091025403784439,
        ];

        let input = vec![
            1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
        ];

        let handler = MoDwtHandler::<f64>::new(
            fill_wavelet(&DaubechiesFamily::Db2.get_wavelet()).unwrap(),
            BorderMode::Wrap,
        );
        let result = handler.dwt(&input, 0).unwrap();

        result.details.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (R[i] - x).abs() < 1e-7,
                "approximations difference expected to be < 1e-7, but values were ref {}, derived {}",
                R[i],
                x
            );
        });
        result.approximations.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (G[i] - x).abs() < 1e-7,
                "details difference expected to be < 1e-7, but values were ref {}, derived {}",
                G[i],
                x
            );
        });
    }

    #[cfg(all(target_arch = "wasm32", feature = "wasm"))]
    #[wasm_bindgen_test]
    fn test_modwt_wasm() {
        const R: [f64; 16] = [
            0.2933012701892219,
            -0.34330127018922196,
            -0.11895825622994272,
            0.0,
            1.0245190528383288,
            -0.06698729810778081,
            -0.0915063509461096,
            -0.6830127018922193,
            -0.3196152422706633,
            -0.9586696879329399,
            2.5532849302036027,
            -2.0158493649053892,
            1.0346315822562817,
            1.6369546181365429,
            -1.2256569860407205,
            -0.7191342951089922,
        ];

        const G: [f64; 16] = [
            0.6151923788646684,
            0.9151923788646683,
            1.0779328524455039,
            1.6339745962155612,
            2.90849364905389,
            3.6160254037844384,
            2.707531754730548,
            1.1830127018922192,
            0.2803847577293368,
            0.3770998275257337,
            2.571715069796397,
            4.45915063509461,
            4.177932852445504,
            5.374519052838329,
            5.310816684934151,
            2.091025403784439,
        ];

        let input = vec![
            1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
        ];

        let handler = MoDwtHandler::<f64>::new(
            fill_wavelet(&DaubechiesFamily::Db2.get_wavelet()).unwrap(),
            BorderMode::Wrap,
        );
        let result = handler.dwt(&input, 0).unwrap();

        result.details.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (R[i] - x).abs() < 1e-7,
                "approximations difference expected to be < 1e-7, but values were ref {}, derived {}",
                R[i],
                x
            );
        });
        result.approximations.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (G[i] - x).abs() < 1e-7,
                "details difference expected to be < 1e-7, but values were ref {}, derived {}",
                G[i],
                x
            );
        });
    }

    #[test]
    fn test_swt() {
        const R: [f64; 16] = [
            -0.16823237931663843,
            2.220446049250313e-16,
            1.4488887394336025,
            -0.09473434549075282,
            -0.12940952255126026,
            -0.9659258262890682,
            -0.45200421036033434,
            -1.3557636745107464,
            3.6108901768967767,
            -2.850841511550392,
            1.4631900156863689,
            2.3150034219579703,
            -1.7333407324761183,
            -1.0170094733107524,
            0.4147906341628533,
            -0.48550131228150795,
        ];

        const G: [f64; 16] = [
            1.524427259255948,
            2.310789034541149,
            4.113231164568025,
            5.1138321679176,
            3.829028128095766,
            1.6730326074756159,
            0.3965239270635227,
            0.5332996904554477,
            3.6369543302653353,
            6.3061913048154,
            5.9084893026125425,
            7.600717735756567,
            7.510628983111198,
            2.9571564852986305,
            0.8700134056589814,
            1.29427747437091,
        ];

        let input = vec![
            1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
        ];

        let handler = MoDwtHandler::<f64>::new_stationary(
            fill_wavelet(&DaubechiesFamily::Db2.get_wavelet()).unwrap(),
            BorderMode::Wrap,
        );
        let result = handler.dwt(&input, 1).unwrap();

        result.details.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (R[i] - x).abs() < 1e-7,
                "approximations difference expected to be < 1e-7, but values were ref {}, derived {}",
                R[i],
                x
            );
        });
        result.approximations.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (G[i] - x).abs() < 1e-7,
                "details difference expected to be < 1e-7, but values were ref {}, derived {}",
                G[i],
                x
            );
        });

        assert!(handler.idwt(&result.to_ref(), 0).is_ok());
    }

    #[test]
    fn test_swt_round_trip() {
        let input = vec![
            1.0,
            2.0,
            3.0,
            4.0,
            2.0,
            1.0,
            0.0,
            1.0,
            2.4,
            6.5,
            2.4,
            6.4,
            5.2,
            0.6,
            0.5,
            1.3,
            1.524427259255948,
            2.310789034541149,
            4.113231164568025,
            5.1138321679176,
            3.829028128095766,
            1.6730326074756159,
            0.3965239270635227,
            0.5332996904554477,
            3.6369543302653353,
            6.3061913048154,
            5.9084893026125425,
            7.600717735756567,
            7.510628983111198,
            2.9571564852986305,
            0.8700134056589814,
            1.29427747437091,
            -0.16823237931663843,
            2.220446049250313e-16,
            1.4488887394336025,
            -0.09473434549075282,
            -0.12940952255126026,
            -0.9659258262890682,
            -0.45200421036033434,
            -1.3557636745107464,
            3.6108901768967767,
            -2.850841511550392,
            1.4631900156863689,
            2.3150034219579703,
            -1.7333407324761183,
            -1.0170094733107524,
            0.4147906341628533,
            -0.48550131228150795,
        ];

        let modes = [BorderMode::Wrap];

        for mode in modes.iter() {
            let handler = MoDwtHandler::<f64>::new_stationary(
                fill_wavelet(&DaubechiesFamily::Db3.get_wavelet()).unwrap(),
                *mode,
            );
            let result = handler.dwt(&input, 1).unwrap();
            let inverse = handler.idwt(&result.to_ref(), 1).unwrap();

            input.iter().enumerate().for_each(|(i, x)| {
                assert!(
                    (inverse[i] - x).abs() < 1e-7,
                    "approximations difference expected to be < 1e-7, but values were ref {}, derived {} for mode {mode}",
                    inverse[i],
                    x
                );
            });
        }
    }

    #[test]
    fn test_modwt_round_trip_boundary() {
        let input = vec![
            1.0,
            2.0,
            3.0,
            4.0,
            2.0,
            1.0,
            0.0,
            1.0,
            2.4,
            6.5,
            2.4,
            6.4,
            5.2,
            0.6,
            0.5,
            1.3,
            1.524427259255948,
            2.310789034541149,
            4.113231164568025,
            5.1138321679176,
            3.829028128095766,
            1.6730326074756159,
            0.3965239270635227,
            0.5332996904554477,
            3.6369543302653353,
            6.3061913048154,
            5.9084893026125425,
            7.600717735756567,
            7.510628983111198,
            2.9571564852986305,
            0.8700134056589814,
            1.29427747437091,
            -0.16823237931663843,
            2.220446049250313e-16,
            1.4488887394336025,
            -0.09473434549075282,
            -0.12940952255126026,
            -0.9659258262890682,
            -0.45200421036033434,
            -1.3557636745107464,
            3.6108901768967767,
            -2.850841511550392,
            1.4631900156863689,
            2.3150034219579703,
            -1.7333407324761183,
            -1.0170094733107524,
            0.4147906341628533,
            -0.48550131228150795,
        ];

        let modes = [BorderMode::Wrap];

        for mode in modes.iter() {
            let handler = MoDwtHandler::<f64>::new(
                fill_wavelet(&DaubechiesFamily::Db13.get_wavelet()).unwrap(),
                *mode,
            );
            let result = handler.dwt(&input, 1).unwrap();
            let inverse = handler.idwt(&result.to_ref(), 1).unwrap();

            input.iter().enumerate().for_each(|(i, x)| {
                assert!(
                    (inverse[i] - x).abs() < 1e-7,
                    "approximations difference expected to be < 1e-7, but values were ref {}, derived {} for mode {mode}",
                    inverse[i],
                    x
                );
            });
        }
    }

    #[test]
    fn test_modwt_db3() {
        const R: [f64; 16] = [
            0.7602005573613583,
            -0.20460444229355834,
            0.031279535771333355,
            0.11590406020442046,
            0.7380821865052201,
            -0.5355073542867561,
            -0.23060956154468737,
            -0.43495985349740746,
            0.13099780857472543,
            -0.37462702267183434,
            2.2930728685639945,
            -2.4185462121486423,
            1.1972919390341685,
            0.9679601951536156,
            -1.7703153342661122,
            -0.265619370459838,
        ];

        const G: [f64; 16] = [
            4.566142756803549,
            1.5934350905820895,
            0.7075834751459268,
            0.9119775689394413,
            1.0484786032652609,
            1.874105730934265,
            3.2315220628602686,
            3.5677411859496435,
            2.406598727191949,
            0.9624666820881184,
            -0.0016288718513219717,
            0.7448769571356894,
            3.2320012886407072,
            4.143420004920055,
            4.4593019579436595,
            5.851976779450698,
        ];

        let input = vec![
            1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
        ];

        let handler = MoDwtHandler::<f64>::new(
            fill_wavelet(&DaubechiesFamily::Db3.get_wavelet()).unwrap(),
            BorderMode::Wrap,
        );
        let result = handler.dwt(&input, 0).unwrap();
        result.details.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (R[i] - x).abs() < 1e-7,
                "approximations difference expected to be < 1e-7, but values were ref {}, derived {}",
                R[i],
                x
            );
        });
        result.approximations.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (G[i] - x).abs() < 1e-7,
                "details difference expected to be < 1e-7, but values were ref {}, derived {}",
                G[i],
                x
            );
        });
    }

    #[test]
    fn test_modwt_db4() {
        const R: [f64; 16] = [
            0.9820692184196739,
            -0.38419579610469146,
            -0.0392393098188637,
            0.08274054649875051,
            0.46269495045245645,
            -0.7433775852034066,
            -0.058493625244623426,
            -0.10813511967149075,
            0.3617186081470942,
            -0.2314441541587134,
            1.7495123518783358,
            -2.6825617986200347,
            1.5204016306132757,
            0.516923410933862,
            -1.8286638244473488,
            0.40005049632572476,
        ];

        const G: [f64; 16] = [
            4.9784271443926595,
            5.904326868197376,
            3.802697722440679,
            1.2988430347048523,
            0.7895575300847464,
            0.8745725710108443,
            1.0879364509441398,
            2.1828050722191965,
            3.460061080601454,
            3.4119139535881344,
            2.1618909334865553,
            0.6436791036056402,
            -0.13595163054590922,
            1.3860710148361446,
            3.5053807685956766,
            3.947788381837811,
        ];

        let input = vec![
            1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
        ];

        let handler = MoDwtHandler::<f64>::new(
            fill_wavelet(&DaubechiesFamily::Db4.get_wavelet()).unwrap(),
            BorderMode::Wrap,
        );
        let result = handler.dwt(&input, 0).unwrap();
        result.details.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (R[i] - x).abs() < 1e-7,
                "approximations difference expected to be < 1e-7, but values were ref {}, derived {}",
                R[i],
                x
            );
        });
        result.approximations.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (G[i] - x).abs() < 1e-7,
                "details difference expected to be < 1e-7, but values were ref {}, derived {}",
                G[i],
                x
            );
        });
    }

    #[test]
    fn test_modwt_db3_level() {
        const R: [f64; 16] = [
            -0.7572385310039746,
            0.14621490277526755,
            0.6015285930082527,
            0.5012447447536913,
            -0.39337009236090054,
            -1.1949192562149717,
            -1.310574464440232,
            -0.9687514441521241,
            0.35229038297998505,
            1.6332941447543012,
            2.0139256992513395,
            1.9203164675168596,
            0.7983182403848902,
            -0.5845897913145967,
            -1.3048798278193603,
            -1.4528097681184267,
        ];

        const G: [f64; 16] = [
            1.860405833627104,
            2.1510852675498118,
            2.4534026816895635,
            2.698279161983151,
            3.0110144569919797,
            3.1997896209895167,
            3.162448553121543,
            3.1657858613815844,
            3.0520941663728953,
            2.7614147324501874,
            2.459097318310435,
            2.2142208380168484,
            1.9014855430080195,
            1.712710379010483,
            1.750051446878456,
            1.746714138618416,
        ];

        let input = vec![
            1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
        ];

        let handler = MoDwtHandler::<f64>::new(
            fill_wavelet(&DaubechiesFamily::Db3.get_wavelet()).unwrap(),
            BorderMode::Wrap,
        );
        let result = handler.dwt(&input, 3).unwrap();
        result.details.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (R[i] - x).abs() < 1e-7,
                "approximations difference expected to be < 1e-7, but values were ref {}, derived {}",
                R[i],
                x
            );
        });
        result.approximations.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (G[i] - x).abs() < 1e-7,
                "details difference expected to be < 1e-7, but values were ref {}, derived {}",
                G[i],
                x
            );
        });
    }

    #[test]
    fn test_modwt_db3_level_odd() {
        const R: [f64; 17] = [
            0.8864668484721063,
            -0.7918190686469812,
            -0.037439105232348835,
            0.20833038508541157,
            0.7679726863473504,
            -0.5355073542867561,
            -0.23060956154468737,
            -0.43495985349740746,
            0.13099780857472543,
            -0.37462702267183434,
            2.2930728685639945,
            -2.4185462121486423,
            1.1972919390341685,
            0.9679601951536156,
            -1.7703153342661122,
            -0.265619370459838,
            0.4073501515232355,
        ];

        const G: [f64; 17] = [
            1.4779021844808506,
            0.5998900177564377,
            1.5307258814050357,
            1.7848346015519732,
            1.3307589279357592,
            1.874105730934265,
            3.2315220628602686,
            3.5677411859496435,
            2.406598727191949,
            0.9624666820881184,
            -0.0016288718513219717,
            0.7448769571356894,
            3.2320012886407072,
            4.143420004920055,
            4.4593019579436595,
            5.851976779450698,
            4.603505881606212,
        ];

        let input = vec![
            1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3, 2.5,
        ];

        let handler = MoDwtHandler::<f64>::new(
            fill_wavelet(&DaubechiesFamily::Db3.get_wavelet()).unwrap(),
            BorderMode::Wrap,
        );
        let result = handler.dwt(&input, 0).unwrap();
        result.details.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (R[i] - x).abs() < 1e-7,
                "approximations difference expected to be < 1e-7, but values were ref {}, derived {}",
                R[i],
                x
            );
        });
        result.approximations.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (G[i] - x).abs() < 1e-7,
                "details difference expected to be < 1e-7, but values were ref {}, derived {}",
                G[i],
                x
            );
        });
    }

    #[test]
    fn test_modwt_db2_level_odd() {
        const R: [f64; 17] = [
            0.7500000000000001,
            -0.5000000000000001,
            -0.5000000000000001,
            -0.5,
            1.0000000000000002,
            0.5000000000000001,
            0.5000000000000001,
            -0.5000000000000001,
            -0.7000000000000001,
            -2.0500000000000007,
            2.0500000000000007,
            -2.000000000000001,
            0.6000000000000004,
            2.3000000000000003,
            0.04999999999999999,
            -0.40000000000000013,
            -0.6000000000000001,
        ];

        const G: [f64; 17] = [
            1.7500000000000004,
            1.5000000000000004,
            2.5000000000000004,
            3.500000000000001,
            3.000000000000001,
            1.5000000000000004,
            0.5000000000000001,
            0.5000000000000001,
            1.7000000000000004,
            4.450000000000001,
            4.450000000000001,
            4.400000000000001,
            5.800000000000002,
            2.900000000000001,
            0.55,
            0.9000000000000002,
            1.9000000000000004,
        ];

        let input = vec![
            1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3, 2.5,
        ];

        let handler = MoDwtHandler::<f64>::new(
            fill_wavelet(&DaubechiesFamily::Db1.get_wavelet()).unwrap(),
            BorderMode::Wrap,
        );
        let result = handler.dwt(&input, 0).unwrap();
        result.details.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (R[i] - x).abs() < 1e-7,
                "approximations difference expected to be < 1e-7, but values were ref {}, derived {}",
                R[i],
                x
            );
        });
        result.approximations.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (G[i] - x).abs() < 1e-7,
                "details difference expected to be < 1e-7, but values were ref {}, derived {}",
                G[i],
                x
            );
        });
    }

    #[test]
    fn test_modwt_round_trip() {
        const R: [f64; 16] = [
            0.2933012701892219,
            -0.34330127018922196,
            -0.11895825622994272,
            0.0,
            1.0245190528383288,
            -0.06698729810778081,
            -0.0915063509461096,
            -0.6830127018922193,
            -0.3196152422706633,
            -0.9586696879329399,
            2.5532849302036027,
            -2.0158493649053892,
            1.0346315822562817,
            1.6369546181365429,
            -1.2256569860407205,
            -0.7191342951089922,
        ];

        const G: [f64; 16] = [
            0.6151923788646684,
            0.9151923788646683,
            1.0779328524455039,
            1.6339745962155612,
            2.90849364905389,
            3.6160254037844384,
            2.707531754730548,
            1.1830127018922192,
            0.2803847577293368,
            0.3770998275257337,
            2.571715069796397,
            4.45915063509461,
            4.177932852445504,
            5.374519052838329,
            5.310816684934151,
            2.091025403784439,
        ];

        let input = vec![
            1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
        ];

        let handler = MoDwtHandler::<f64>::new(
            fill_wavelet(&DaubechiesFamily::Db2.get_wavelet()).unwrap(),
            BorderMode::Wrap,
        );
        let result = handler.dwt(&input, 1).unwrap();
        result.details.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (R[i] - x).abs() < 1e-7,
                "approximations difference expected to be < 1e-7, but values were ref {}, derived {}",
                R[i],
                x
            );
        });
        result.approximations.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (G[i] - x).abs() < 1e-7,
                "details difference expected to be < 1e-7, but values were ref {}, derived {}",
                G[i],
                x
            );
        });

        let inverse = handler.idwt(&result.to_ref(), 1).unwrap();
        inverse.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-7,
                "reconstruct difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
    }

    #[test]
    fn test_modwt_round_trip_multi() {
        let input = vec![
            1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
        ];

        let handler = MoDwtHandler::<f64>::new(
            fill_wavelet(&DaubechiesFamily::Db2.get_wavelet()).unwrap(),
            BorderMode::Wrap,
        );
        let result = handler.multi_dwt(&input, 3).unwrap();
        let inverse = handler.multi_idwt(&result).unwrap();

        inverse.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-7,
                "reconstruct difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
    }

    #[test]
    fn test_modwt_round_trip_multi_f32_db2() {
        let input = vec![
            1.0f32, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
        ];

        let handler = MoDwtHandler::<f32>::new(
            fill_wavelet(&DaubechiesFamily::Db2.get_wavelet()).unwrap(),
            BorderMode::Wrap,
        );
        let result = handler.multi_dwt(&input, 3).unwrap();
        let inverse = handler.multi_idwt(&result).unwrap();

        inverse.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-5,
                "reconstruct difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
    }

    #[test]
    fn test_modwt_round_trip_multi_f32_db3() {
        let input = vec![
            1.0f32, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
            1.0f32, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
            1.0f32, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
            1.0f32, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5,
        ];

        let handler = MoDwtHandler::<f32>::new(
            fill_wavelet(&DaubechiesFamily::Db3.get_wavelet()).unwrap(),
            BorderMode::Wrap,
        );
        let result = handler.multi_dwt(&input, 3).unwrap();
        let inverse = handler.multi_idwt(&result).unwrap();

        inverse.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-5,
                "reconstruct difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
    }

    #[test]
    fn test_modwt_round_trip_multi_f32_db4() {
        let input = vec![
            1.0f32, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
            1.0f32, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
            1.0f32, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
            1.0f32, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5,
        ];

        let handler = MoDwtHandler::<f32>::new(
            fill_wavelet(&DaubechiesFamily::Db4.get_wavelet()).unwrap(),
            BorderMode::Wrap,
        );
        let result = handler.multi_dwt(&input, 3).unwrap();
        let inverse = handler.multi_idwt(&result).unwrap();

        inverse.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-5,
                "reconstruct difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
    }

    #[test]
    fn test_modwt_round_trip_multi_f32_db8() {
        let input = vec![
            1.0f32, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
            1.0f32, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
            1.0f32, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
            1.0f32, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5,
        ];

        let handler = MoDwtHandler::<f32>::new(
            fill_wavelet(&DaubechiesFamily::Db8.get_wavelet()).unwrap(),
            BorderMode::Wrap,
        );
        let result = handler.multi_dwt(&input, 3).unwrap();
        let inverse = handler.multi_idwt(&result).unwrap();

        inverse.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-5,
                "reconstruct difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
    }

    #[cfg(all(target_arch = "wasm32", feature = "wasm"))]
    #[wasm_bindgen_test]
    fn test_modwt_round_trip_multi_f32_db8_wasm() {
        let input = vec![
            1.0f32, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
            1.0f32, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
            1.0f32, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
            1.0f32, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5,
        ];

        let handler = MoDwtHandler::<f32>::new(
            fill_wavelet(&DaubechiesFamily::Db8.get_wavelet()).unwrap(),
            BorderMode::Wrap,
        );
        let result = handler.multi_dwt(&input, 3).unwrap();
        let inverse = handler.multi_idwt(&result).unwrap();

        inverse.iter().enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-5,
                "reconstruct difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
    }
}
