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
use crate::err::{OscletError, try_vec};
use crate::{
    Dwt, DwtExecutor, DwtForwardExecutor, DwtInverseExecutor, DwtRef, DwtSize,
    IncompleteDwtExecutor, MultiDwt, MultiLevelDwtRef, WaveletSample,
};
use num_traits::AsPrimitive;
use std::sync::Arc;

pub(crate) struct CompletedDwtExecutor<T> {
    intercepted: Arc<dyn IncompleteDwtExecutor<T> + Send + Sync>,
    filter_length: usize,
}

impl<T> CompletedDwtExecutor<T> {
    pub(crate) fn new(intercepted: Arc<dyn IncompleteDwtExecutor<T> + Send + Sync>) -> Self {
        let filter_length = intercepted.filter_length();
        Self {
            intercepted,
            filter_length,
        }
    }
}

impl<T> DwtForwardExecutor<T> for CompletedDwtExecutor<T> {
    fn execute_forward(
        &self,
        input: &[T],
        approx: &mut [T],
        details: &mut [T],
    ) -> Result<(), OscletError> {
        self.intercepted.execute_forward(input, approx, details)
    }

    fn execute_forward_with_scratch(
        &self,
        input: &[T],
        approx: &mut [T],
        details: &mut [T],
        scratch: &mut [T],
    ) -> Result<(), OscletError> {
        self.intercepted
            .execute_forward_with_scratch(input, approx, details, scratch)
    }

    fn required_scratch_size(&self, input_length: usize) -> usize {
        self.intercepted.required_scratch_size(input_length)
    }

    fn dwt_size(&self, input_length: usize) -> DwtSize {
        self.intercepted.dwt_size(input_length)
    }
}

impl<T: Copy + Default> DwtInverseExecutor<T> for CompletedDwtExecutor<T> {
    fn execute_inverse(
        &self,
        approx: &[T],
        details: &[T],
        output: &mut [T],
    ) -> Result<(), OscletError> {
        // Polyphase synthesis fully overwrites `output`, no zeroing needed.
        self.intercepted.execute_inverse(approx, details, output)
    }

    fn idwt_size(&self, input_length: DwtSize) -> usize {
        self.intercepted.idwt_size(input_length)
    }
}

impl<T: Copy + Default> IncompleteDwtExecutor<T> for CompletedDwtExecutor<T> {
    fn filter_length(&self) -> usize {
        self.filter_length
    }
}

impl<T: WaveletSample> DwtExecutor<T> for CompletedDwtExecutor<T>
where
    f64: AsPrimitive<T>,
{
    fn dwt(&self, signal: &[T], level: usize) -> Result<Dwt<T>, OscletError> {
        let mut levels = self.multi_dwt(signal, level.max(1))?;
        Ok(levels.levels.pop().unwrap())
    }

    fn multi_dwt(&self, signal: &[T], levels: usize) -> Result<MultiDwt<T>, OscletError> {
        let levels = levels.max(1);
        let mut scratch =
            try_vec![T::default(); self.intercepted.required_scratch_size(signal.len())];
        let mut levels_store: Vec<Dwt<T>> = Vec::with_capacity(levels);

        for _ in 0..levels {
            // every level consumes the previous approximation, no copies needed
            let input: &[T] = match levels_store.last() {
                Some(prev) => &prev.approximations,
                None => signal,
            };
            if levels > 1 && self.filter_length > input.len() {
                return Err(OscletError::BufferWasTooSmallForLevel);
            }

            let dwt_size = self.intercepted.dwt_size(input.len());
            let mut approx = try_vec![T::default(); dwt_size.approx_length];
            let mut details = try_vec![T::default(); dwt_size.details_length];

            let required = self.intercepted.required_scratch_size(input.len());
            if scratch.len() < required {
                scratch.resize(required, T::default());
            }
            self.intercepted.execute_forward_with_scratch(
                input,
                &mut approx,
                &mut details,
                &mut scratch,
            )?;

            levels_store.push(Dwt {
                approximations: approx,
                details,
            });
        }

        Ok(MultiDwt {
            levels: levels_store,
        })
    }

    fn idwt(&self, dwt: &DwtRef<'_, T>) -> Result<Vec<T>, OscletError> {
        if dwt.details.len() != dwt.approximations.len() {
            return Err(OscletError::ApproxDetailsNotMatches(
                dwt.approximations.len(),
                dwt.details.len(),
            ));
        }
        let output_length = self.intercepted.idwt_size(DwtSize {
            approx_length: dwt.approximations.len(),
            details_length: dwt.details.len(),
        });
        let mut output = try_vec![T::default(); output_length];

        self.intercepted
            .execute_inverse(dwt.approximations, dwt.details, &mut output)?;

        Ok(output)
    }

    fn multi_idwt(&self, dwt: &MultiLevelDwtRef<'_, T>) -> Result<Vec<T>, OscletError> {
        if dwt.details.is_empty() || dwt.approximations.is_empty() {
            return Err(OscletError::ZeroedBaseSize);
        }
        let current_approximations = dwt.approximations;
        let mut output = self.idwt(&DwtRef {
            approximations: current_approximations,
            details: dwt.details.last().unwrap(),
        })?;
        if dwt.details.len() == 1 {
            return Ok(output);
        }
        let details_remainder = &dwt.details[..dwt.details.len() - 1];
        // Two buffers sized up-front, alternating so that the last level lands
        // in the larger one: no per-level allocations.
        let mut sizes = Vec::with_capacity(details_remainder.len());
        let mut cur_len = output.len();
        for details in details_remainder.iter().rev() {
            if cur_len < details.len() {
                return Err(OscletError::ApproxDetailsNotMatches(cur_len, details.len()));
            }
            cur_len = self.intercepted.idwt_size(DwtSize {
                approx_length: details.len(),
                details_length: details.len(),
            });
            sizes.push(cur_len);
        }
        let final_len = *sizes.last().unwrap();
        let other_len = sizes.iter().rev().skip(1).copied().max().unwrap_or(0);
        let mut big = try_vec![T::default(); final_len];
        let mut small = try_vec![T::default(); other_len.max(output.len())];
        let mut src_is_small = sizes.len() % 2 == 1;
        {
            let first = if src_is_small { &mut small } else { &mut big };
            first[..output.len()].copy_from_slice(&output);
        }
        let mut src_len = output.len();
        for (details, &dst_len) in details_remainder.iter().rev().zip(sizes.iter()) {
            let (src, dst) = if src_is_small {
                (&small[..src_len], &mut big[..dst_len])
            } else {
                (&big[..src_len], &mut small[..dst_len])
            };
            self.intercepted
                .execute_inverse(&src[..details.len()], details, dst)?;
            src_len = dst_len;
            src_is_small = !src_is_small;
        }
        debug_assert!(!src_is_small && src_len == final_len);
        output = big;

        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use crate::completed::CompletedDwtExecutor;
    use crate::poly::PolyDwt;
    use crate::{BorderMode, DaubechiesFamily, DwtExecutor, WaveletFilterProvider};
    use std::sync::Arc;

    #[test]
    fn test_db8_even_big() {
        let data_length = 86;
        let mut input = vec![0.; data_length];
        for i in 0..data_length {
            input[i] = i as f32 / data_length as f32;
        }
        let db4 = CompletedDwtExecutor::new(Arc::new(PolyDwt::<f32>::new(
            BorderMode::Wrap,
            DaubechiesFamily::Db4.get_wavelet().as_ref(),
        )));
        let dwt = db4.dwt(&input, 1).unwrap();

        let reconstructed = db4.idwt(&dwt.to_ref()).unwrap();
        reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-3,
                "reconstructed difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
    }

    #[test]
    fn test_db4_even_big_mdwt() {
        let data_length = 86;
        let mut input = vec![0.; data_length];
        for i in 0..data_length {
            input[i] = i as f32 / data_length as f32;
        }
        let db4 = CompletedDwtExecutor::new(Arc::new(PolyDwt::<f32>::new(
            BorderMode::Wrap,
            DaubechiesFamily::Db4.get_wavelet().as_ref(),
        )));
        _ = db4.multi_dwt(&input, 4).unwrap();
    }
}
