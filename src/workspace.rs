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
use crate::err::try_vec;
use crate::{Dwt, DwtExecutor, MultiDwt, OscletError};
use std::sync::Arc;

/// Reusable coefficient and reconstruction storage for a sequence of 1D signals.
///
/// The first [forward](Self::forward) call allocates the buffers. A change of
/// input length builds a new set. For a fixed length, the floating-point
/// polyphase and CDF executors allocate nothing on subsequent forward and
/// inverse calls. Other executors may allocate internally.
///
/// The workspace runs the executor's single-level transform at each scale.
/// For dilated MODWT and SWT use [`crate::MoDwtExecutor`] directly.
///
/// ```
/// use osclet::{BorderMode, DaubechiesFamily, DwtWorkspace, Osclet};
///
/// let filter = Osclet::make_daubechies_f32(DaubechiesFamily::Db2, BorderMode::Reflect);
/// let mut workspace = DwtWorkspace::new(filter, 3);
/// for signal in [[1.0; 128], [2.0; 128]] {
///     let bands = workspace.forward(&signal)?;
///     assert_eq!(bands.levels.len(), 3);
///     let restored = workspace.inverse()?;
///     assert!((restored[0] - signal[0]).abs() < 1e-5);
/// }
/// # Ok::<(), osclet::OscletError>(())
/// ```
pub struct DwtWorkspace<T> {
    executor: Arc<dyn DwtExecutor<T> + Send + Sync>,
    depth: usize,
    input_len: usize,
    bands: MultiDwt<T>,
    inverse_lengths: Vec<usize>,
    output: Vec<T>,
    scratch: Vec<T>,
}

impl<T: Copy + Default> DwtWorkspace<T> {
    /// Binds the workspace to a filter and a decomposition depth.
    /// As in [`DwtExecutor::multi_dwt`], a depth of zero requests one level.
    pub fn new(executor: Arc<dyn DwtExecutor<T> + Send + Sync>, levels: usize) -> Self {
        Self {
            executor,
            depth: levels.max(1),
            input_len: 0,
            bands: MultiDwt { levels: Vec::new() },
            inverse_lengths: Vec::new(),
            output: Vec::new(),
            scratch: Vec::new(),
        }
    }

    /// Decomposes a signal, replacing all previously stored coefficients.
    /// Each level uses the preceding level's approximation directly.
    /// A rejected change of input length leaves the previous bands intact.
    pub fn forward(&mut self, signal: &[T]) -> Result<&MultiDwt<T>, OscletError> {
        if signal.is_empty() {
            return Err(OscletError::ZeroedBaseSize);
        }
        if signal.len() != self.input_len {
            self.initialize(signal)?;
        } else {
            let mut input = signal;
            for level in &mut self.bands.levels {
                self.executor.execute_forward_with_scratch(
                    input,
                    &mut level.approximations,
                    &mut level.details,
                    &mut self.scratch,
                )?;
                input = &level.approximations;
            }
        }
        Ok(&self.bands)
    }

    // Build the new shape separately so a rejected length leaves the last
    // successful decomposition available. Validate each level by running it
    // before querying its inverse size. Lifting filters accept rows shorter
    // than their nominal filter length.
    fn initialize(&mut self, signal: &[T]) -> Result<(), OscletError> {
        let mut levels: Vec<Dwt<T>> = Vec::new();
        levels
            .try_reserve_exact(self.depth)
            .map_err(|_| OscletError::OutOfMemory(self.depth))?;
        let mut inverse_lengths = try_vec![0; self.depth];
        let mut capacity = [0; 2];
        let mut scratch = Vec::new();
        for (i, length) in inverse_lengths.iter_mut().enumerate() {
            let input = levels
                .last()
                .map_or(signal, |l| l.approximations.as_slice());
            let size = self.executor.dwt_size(input.len());
            let required = self.executor.required_scratch_size(input.len());
            if scratch.len() < required {
                scratch = try_vec![T::default(); required];
            }
            let mut band = Dwt {
                approximations: try_vec![T::default(); size.approx_length],
                details: try_vec![T::default(); size.details_length],
            };
            self.executor.execute_forward_with_scratch(
                input,
                &mut band.approximations,
                &mut band.details,
                &mut scratch,
            )?;
            *length = self.executor.idwt_size(size);
            if *length < input.len() {
                return Err(OscletError::OutputSizeIsNotValid(*length, input.len()));
            }
            capacity[i % 2] = capacity[i % 2].max(*length);
            levels.push(band);
        }

        // Odd-indexed inverse stages can reuse the forward scratch space.
        if scratch.len() < capacity[1] {
            scratch = try_vec![T::default(); capacity[1]];
        }
        self.output = try_vec![T::default(); capacity[0]];
        self.scratch = scratch;
        self.bands = MultiDwt { levels };
        self.inverse_lengths = inverse_lengths;
        self.input_len = signal.len();
        Ok(())
    }

    /// Returns the current bands, empty before the first successful forward call.
    pub fn coefficients(&self) -> &MultiDwt<T> {
        &self.bands
    }

    /// Gives mutable approximation and detail slices for a zero-based level.
    /// Level zero is the finest scale. Reconstruction uses every detail band
    /// and only the coarsest approximation.
    pub fn level_mut(&mut self, index: usize) -> Option<(&mut [T], &mut [T])> {
        let band = self.bands.levels.get_mut(index)?;
        Some((&mut band.approximations, &mut band.details))
    }

    /// Reconstructs the current coefficients without modifying them.
    /// Returns [`OscletError::ZeroedBaseSize`] before the first forward call.
    /// As with [`DwtExecutor::multi_idwt`], an odd-length polyphase input
    /// produces one extra border sample at the end of the returned slice.
    pub fn inverse(&mut self) -> Result<&[T], OscletError> {
        let levels = &self.bands.levels;
        let deepest = levels.last().ok_or(OscletError::ZeroedBaseSize)?;
        for (i, band) in levels.iter().enumerate().rev() {
            // Always finish in output, regardless of the number of levels.
            let (src, dst) = if i % 2 == 0 {
                (&self.scratch, &mut self.output)
            } else {
                (&self.output, &mut self.scratch)
            };
            let approx = if i + 1 == levels.len() {
                &deepest.approximations
            } else {
                // Discard any padding from reconstruction at the coarser level.
                &src[..band.approximations.len()]
            };
            self.executor.execute_inverse(
                approx,
                &band.details,
                &mut dst[..self.inverse_lengths[i]],
            )?;
        }
        Ok(&self.output[..self.inverse_lengths[0]])
    }
}

#[cfg(test)]
mod tests;
