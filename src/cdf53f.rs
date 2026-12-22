/*
 * // Copyright (c) Radzivon Bartoshyk 11/2025. All rights reserved.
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
use crate::lifting::{LiftKernels, LiftKernelsProvider};
use crate::{
    Dwt, DwtExecutor, DwtForwardExecutor, DwtInverseExecutor, DwtSize, IncompleteDwtExecutor,
    MultiDwt, WaveletSample,
};

pub(crate) struct Cdf53<T> {
    kernels: LiftKernels<T>,
}

impl<T: LiftKernelsProvider> Default for Cdf53<T> {
    fn default() -> Self {
        Self {
            kernels: T::lift_kernels(),
        }
    }
}

impl<T: WaveletSample> DwtForwardExecutor<T> for Cdf53<T> {
    /// Perform the forward CDF 5/3 DWT (lifting scheme) on a 1D signal.
    /// Splits the signal into approximation (low-pass) and detail (high-pass) coefficients.
    fn execute_forward(
        &self,
        input: &[T],
        approx: &mut [T],
        details: &mut [T],
    ) -> Result<(), OscletError> {
        let n = input.len();
        if n < 3 {
            return Err(OscletError::MinFilterSize(n, 3));
        }
        if approx.len() != n.div_ceil(2) {
            return Err(OscletError::ApproxSizeNotMatches(approx.len(), n));
        }
        if details.len() != n / 2 {
            return Err(OscletError::ApproxSizeNotMatches(details.len(), n));
        }
        self.kernels.forward53(input, approx, details);
        Ok(())
    }

    fn execute_forward_with_scratch(
        &self,
        input: &[T],
        approx: &mut [T],
        details: &mut [T],
        _: &mut [T],
    ) -> Result<(), OscletError> {
        self.execute_forward(input, approx, details)
    }

    fn required_scratch_size(&self, _: usize) -> usize {
        0
    }

    #[inline]
    fn dwt_size(&self, input_length: usize) -> DwtSize {
        DwtSize {
            approx_length: input_length.div_ceil(2).max(2),
            details_length: (input_length / 2).max(1),
        }
    }
}

impl<T: WaveletSample> DwtInverseExecutor<T> for Cdf53<T> {
    /// Perform the inverse CDF 5/3 DWT (lifting scheme) to reconstruct the original signal.
    fn execute_inverse(
        &self,
        approx: &[T],
        details: &[T],
        output: &mut [T],
    ) -> Result<(), OscletError> {
        let n = approx.len() + details.len();
        if n != output.len() {
            return Err(OscletError::OutputSizeIsNotValid(output.len(), n));
        }
        let inputs_size = self.dwt_size(output.len());
        if inputs_size.approx_length != approx.len() {
            return Err(OscletError::ApproxSizeNotMatches(
                inputs_size.approx_length,
                approx.len(),
            ));
        }
        if inputs_size.details_length != details.len() {
            return Err(OscletError::ApproxSizeNotMatches(
                inputs_size.approx_length,
                approx.len(),
            ));
        }
        if n < 3 {
            return Err(OscletError::MinFilterSize(n, 3));
        }
        self.kernels.inverse53(approx, details, output);
        Ok(())
    }

    fn idwt_size(&self, input_length: DwtSize) -> usize {
        (input_length.approx_length + input_length.details_length).max(3)
    }
}

impl<T: WaveletSample> IncompleteDwtExecutor<T> for Cdf53<T> {
    fn filter_length(&self) -> usize {
        6
    }
}

macro_rules! define_dwt_cdf_float {
    ($for_clazz: ident, $min_size: expr) => {
        use crate::DwtRef;
        use crate::MultiLevelDwtRef;

        impl<T: WaveletSample> DwtExecutor<T> for $for_clazz<T> {
            fn dwt(&self, signal: &[T], level: usize) -> Result<Dwt<T>, OscletError> {
                let mut levels = self.multi_dwt(signal, level.max(1))?;
                Ok(levels.levels.pop().unwrap())
            }

            fn multi_dwt(&self, signal: &[T], levels: usize) -> Result<MultiDwt<T>, OscletError> {
                if signal.len() < $min_size {
                    return Err(OscletError::BufferWasTooSmallForLevel);
                }
                let levels = levels.max(1);
                let mut levels_store: Vec<Dwt<T>> = Vec::with_capacity(levels);

                for _ in 0..levels {
                    // every level consumes the previous approximation, no copies needed
                    let input: &[T] = match levels_store.last() {
                        Some(prev) => &prev.approximations,
                        None => signal,
                    };
                    if input.len() < $min_size {
                        return Err(OscletError::BufferWasTooSmallForLevel);
                    }

                    let mut approx = try_vec![T::default(); input.len().div_ceil(2)];
                    let mut details = try_vec![T::default(); input.len() / 2];

                    self.execute_forward(input, &mut approx, &mut details)?;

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
                let mut output = try_vec![T::default(); dwt.details.len() + dwt.approximations.len()];
                self.execute_inverse(&dwt.approximations, &dwt.details, &mut output)?;
                Ok(output)
            }

            fn multi_idwt(&self, dwt: &MultiLevelDwtRef<'_, T>) -> Result<Vec<T>, OscletError> {
                if dwt.details.is_empty() || dwt.approximations.is_empty() {
                    return Err(OscletError::ZeroedBaseSize);
                }
                let (&deepest, rest) = dwt.details.split_last().unwrap();
                // Each inverse adds exactly its detail length, so the two largest
                // outputs are the full signal and the signal before the finest level.
                let mut len = dwt.approximations.len() + deepest.len();
                let final_len = rest.iter().try_fold(len, |n, d| {
                    n.checked_add(d.len()).ok_or(OscletError::Overflow)
                })?;
                let other_len = rest.first().map_or(0, |d| final_len - d.len());
                let mut current = try_vec![T::default(); final_len];
                let mut next = try_vec![T::default(); other_len];
                // Choose the first destination so the final result fills its buffer.
                if rest.len() % 2 == 1 {
                    std::mem::swap(&mut current, &mut next);
                }
                self.execute_inverse(dwt.approximations, deepest, &mut current[..len])?;
                for details in rest.iter().rev() {
                    let dst_len = len + details.len();
                    self.execute_inverse(&current[..len], details, &mut next[..dst_len])?;
                    std::mem::swap(&mut current, &mut next);
                    len = dst_len;
                }
                Ok(current)
            }
        }
    };
}

pub(crate) use define_dwt_cdf_float;

define_dwt_cdf_float!(Cdf53, 3);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cdf53() {
        let i16_cdf53 = Cdf53::<f32>::default();
        let o_signal = vec![
            10, 20, 30, 40, 50, 60, 70, 80, 52, 63, 13, 255, 63, 42, 32, 12, 52, 54, 23, 125, 23,
            255, 43, 23, 123, 54, 34, 255, 255, 23, 255, 32, 13, 15, 65, 23, 5, 7, 7, 3, 9,
        ]
        .iter()
        .map(|&x| x as f32)
        .collect::<Vec<_>>();

        let mut approx: Vec<f32> = vec![0.; o_signal.len().div_ceil(2)];
        let mut details: Vec<f32> = vec![0.; o_signal.len() / 2];

        let mut restored = vec![0.; o_signal.len()];

        i16_cdf53
            .execute_forward(&o_signal, &mut approx, &mut details)
            .unwrap();

        i16_cdf53
            .execute_inverse(&approx, &details, &mut restored)
            .unwrap();
        o_signal.iter().zip(restored.iter()).enumerate().for_each(|(idx, (o, re))| {
            assert!((o - re).abs() < 1e-3, "Reconstruction difference should be less than 1e-3, but it's not for original o {o}, restored {re} at idx {idx}");
        });
    }

    #[test]
    fn test_cdf53_1() {
        let i16_cdf53 = Cdf53::<f32>::default();
        let o_signal = vec![
            10i16, 20, 30, 40, 50, 60, 70, 80, 52, 63, 13, 255, 63, 42, 32, 12, 52, 54, 23, 125,
            23, 255, 43, 23, 123, 54, 34, 255, 255, 23, 255, 32, 13, 15, 65, 23, 5, 7, 7, 3, 9, 1,
        ]
        .iter()
        .map(|&x| x as f32)
        .collect::<Vec<_>>();

        let mut approx: Vec<f32> = vec![0.; o_signal.len().div_ceil(2)];
        let mut details: Vec<f32> = vec![0.; o_signal.len() / 2];

        let mut restored = vec![0.; o_signal.len()];

        i16_cdf53
            .execute_forward(&o_signal, &mut approx, &mut details)
            .unwrap();

        i16_cdf53
            .execute_inverse(&approx, &details, &mut restored)
            .unwrap();
        o_signal.iter().zip(restored.iter()).enumerate().for_each(|(idx, (o, re))| {
            assert!((o - re).abs() < 1e-3, "Reconstruction difference should be less than 1e-3, but it's not for original o {o}, restored {re} at idx {idx}");
        });
    }

    #[test]
    fn test_cdf53_2() {
        let i16_cdf53 = Cdf53::<f32>::default();
        let o_signal = vec![
            1, 55, 523, 40, 8, 32, 45, 166, 52, 63, 13, 255, 63, 42, 32, 12, 52, 54, 23, 125, 23,
            255, 43, 23, 123, 54, 34, 255, 255, 23, 255, 32, 13, 15, 65, 23, 5, 7, 7, 3, 9, 1,
        ]
        .iter()
        .map(|&x| x as f32)
        .collect::<Vec<_>>();

        let mut approx: Vec<f32> = vec![0.; o_signal.len().div_ceil(2)];
        let mut details: Vec<f32> = vec![0.; o_signal.len() / 2];

        let mut restored = vec![0.; o_signal.len()];

        i16_cdf53
            .execute_forward(&o_signal, &mut approx, &mut details)
            .unwrap();

        i16_cdf53
            .execute_inverse(&approx, &details, &mut restored)
            .unwrap();
        o_signal.iter().zip(restored.iter()).enumerate().for_each(|(idx, (o, re))| {
            assert!((o - re).abs() < 1e-3, "Reconstruction difference should be less than 1e-3, but it's not for original o {o}, restored {re} at idx {idx}");
        });
    }

    #[test]
    fn test_db4_even_big_mdwt() {
        let data_length = 86;
        let mut input = vec![0.; data_length];
        for i in 0..data_length {
            input[i] = i as f32 / data_length as f32;
        }
        let i16_cdf53 = Cdf53::<f32>::default();
        _ = i16_cdf53.multi_dwt(&input, 4).unwrap();
    }

    #[test]
    fn test_cdf97_multilevel() {
        let m_cdf97 = Cdf53::<f32>::default();
        let o_signal = vec![
            1, 55, 523, 40, 8, 32, 45, 166, 52, 63, 13, 255, 63, 42, 32, 12, 52, 54, 23, 125, 23,
            255, 43, 23, 123, 54, 34, 255, 255, 23, 255, 32, 13, 15, 65, 23, 5, 7, 7, 3, 9, 1,
        ]
        .iter()
        .map(|&x| x as f32)
        .collect::<Vec<_>>();

        for levels in 1..=4 {
            let multi = m_cdf97.multi_dwt(&o_signal, levels).unwrap();

            let refs: Vec<&[f32]> = multi.levels.iter().map(|d| d.details.as_slice()).collect();
            let restored = m_cdf97
                .multi_idwt(&MultiLevelDwtRef {
                    approximations: multi.levels.last().unwrap().approximations.as_slice(),
                    details: refs,
                })
                .unwrap();

            assert_eq!(
                restored.len(),
                o_signal.len(),
                "levels={levels}: restored length mismatch"
            );
            o_signal
                .iter()
                .zip(restored.iter())
                .enumerate()
                .for_each(|(idx, (o, re))| {
                    assert!(
                        (o - re).abs() < 1e-3,
                        "levels={levels} idx={idx}: original={o}, restored={re}, diff={}",
                        (o - re).abs()
                    );
                });
        }
    }

    #[test]
    fn cdf_multi_idwt_matches_successive_inverses() {
        use crate::Osclet;
        for transform in [Osclet::make_cdf53_f64(), Osclet::make_cdf97_f64()] {
            for n in 126..=129 {
                let signal: Vec<_> = (0..n).map(|i| (i as f64).sin()).collect();
                for levels in 1..=6 {
                    let coefficients = transform.multi_dwt(&signal, levels).unwrap();
                    let bands = coefficients.to_ref();
                    let mut expected = bands.approximations.to_vec();
                    for details in bands.details.iter().rev() {
                        expected = transform
                            .idwt(&DwtRef {
                                approximations: &expected,
                                details,
                            })
                            .unwrap();
                    }
                    assert_eq!(transform.multi_idwt(&bands).unwrap(), expected);
                }
            }
        }
    }

    #[test]
    fn cdf_multi_idwt_rejects_wrong_intermediate_length() {
        let bands = MultiLevelDwtRef {
            approximations: &[0.; 2],
            details: vec![&[0.; 8], &[0.; 2], &[0.; 2]],
        };
        assert!(matches!(
            Cdf53::<f32>::default().multi_idwt(&bands),
            Err(OscletError::ApproxSizeNotMatches(..))
        ));
    }
}
