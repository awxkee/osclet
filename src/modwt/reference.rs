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

//! Scalar MODWT and SWT checks using only the public filters and executors.
use crate::{BorderMode, DaubechiesFamily, DwtRef, MoDwtExecutor, Osclet, WaveletFilterProvider};
use std::sync::Arc;

fn sample(x: &[f64], p: isize, mode: BorderMode) -> f64 {
    let n = x.len() as isize;
    if (0..n).contains(&p) {
        return x[p as usize];
    }
    let index = match mode {
        BorderMode::Zeros => return 0.0,
        BorderMode::Clamp => p.clamp(0, n - 1),
        BorderMode::Wrap => p.rem_euclid(n),
        BorderMode::Reflect => {
            let q = p.rem_euclid(2 * n);
            q.min(2 * n - 1 - q)
        }
        BorderMode::Reflect101 if n == 1 => 0,
        BorderMode::Reflect101 => {
            let period = 2 * (n - 1);
            let q = p.rem_euclid(period);
            q.min(period - q)
        }
    };
    x[index as usize]
}

fn check<T: Copy + Into<f64>>(
    exec: &dyn MoDwtExecutor<T>,
    family: DaubechiesFamily,
    mode: BorderMode,
    swt: bool,
    cast: fn(f64) -> T,
    tolerance: f64,
) {
    let taps: Vec<f64> = family.get_wavelet().into_owned();
    let gain = if swt {
        1.0
    } else {
        std::f64::consts::FRAC_1_SQRT_2
    };
    let low: Vec<_> = taps.iter().rev().map(|&v| gain * v).collect();
    let high: Vec<_> = taps
        .iter()
        .enumerate()
        .map(|(i, &v)| if i % 2 == 0 { -gain * v } else { gain * v })
        .collect();
    let center = if swt { taps.len() as isize / 2 } else { 0 };
    // Analysis visits taps backwards in time. Synthesis visits them forwards.
    let filter = |x: &[f64], kernel: &[f64], step: isize| -> Vec<f64> {
        (0..x.len() as isize)
            .map(|i| {
                kernel
                    .iter()
                    .enumerate()
                    .map(|(j, &c)| c * sample(x, i + (j as isize - center) * step, mode))
                    .sum()
            })
            .collect()
    };

    for (n, level) in [
        (1, 4usize),
        (2, 5),
        (3, 0),
        (3, 1),
        (7, 5),
        (32, 2),
        (65, 3),
        (128, 9),
        (257, 10),
    ] {
        let compare = |what: &str, actual: &[T], expected: &[f64]| {
            assert_eq!(actual.len(), expected.len());
            for (i, (&got, &want)) in actual.iter().zip(expected).enumerate() {
                let got: f64 = got.into();
                assert!(
                    (got - want).abs() <= tolerance * (1.0 + want.abs()),
                    "{family:?} {mode} swt={swt} n={n} level={level} {what}[{i}] got {got}, expected {want}"
                );
            }
        };
        let x: Vec<_> = (0..n)
            .map(|i| (((i * 47 + i * i) % 251) as f64 - 125.0) / 128.0)
            .collect();
        let input: Vec<_> = x.iter().copied().map(cast).collect();
        let multi = exec.multi_dwt(&input, level).unwrap();
        assert_eq!(multi.levels.len(), level.max(1));
        let mut approx = x.clone();
        let mut detail = Vec::new();
        for (j, band) in multi.levels.iter().enumerate() {
            let step = -(1isize << j);
            detail = filter(&approx, &high, step);
            approx = filter(&approx, &low, step);
            compare("multi_dwt low", &band.approximations, &approx);
            compare("multi_dwt high", &band.details, &detail);
        }
        let band = exec.dwt(&input, level).unwrap();
        compare("dwt low", &band.approximations, &approx);
        compare("dwt high", &band.details, &detail);
        let mut a = vec![cast(f64::NAN); n];
        let mut d = a.clone();
        exec.dwt_execute(&input, &mut a, &mut d, level).unwrap();
        compare("dwt_execute low", &a, &approx);
        compare("dwt_execute high", &d, &detail);

        // Independent coefficients exercise synthesis even when analysis cancels a band.
        let y: Vec<_> = x.iter().rev().copied().collect();
        let details: Vec<_> = y.iter().copied().map(cast).collect();
        let coeffs = DwtRef {
            approximations: &input,
            details: &details,
        };
        let step = 1isize << level.saturating_sub(1);
        let mut expected = filter(&x, &low, step);
        for (lo, hi) in expected.iter_mut().zip(filter(&y, &high, step)) {
            *lo = (*lo + hi) * if swt { 0.5 } else { 1.0 };
        }
        a.fill(cast(f64::NAN));
        d.fill(cast(f64::NAN));
        exec.idwt_execute(&coeffs, &mut a, &mut d, level).unwrap();
        compare("idwt_execute", &a, &expected);
    }
}

#[test]
fn dilated_filters_match_scalar_reference() {
    use BorderMode::*;
    use DaubechiesFamily::*;
    for mode in [Clamp, Wrap, Reflect, Reflect101, Zeros] {
        for family in [Db1, Db2, Db3, Db4, Db5, Db7, Db10] {
            for swt in [false, true] {
                let make_f32 = if swt {
                    Osclet::make_swt_f32
                } else {
                    Osclet::make_modwt_f32
                };
                let make_f64 = if swt {
                    Osclet::make_swt_f64
                } else {
                    Osclet::make_modwt_f64
                };
                let single = make_f32(Arc::new(family), mode).unwrap();
                let double = make_f64(Arc::new(family), mode).unwrap();
                check(single.as_ref(), family, mode, swt, |v| v as f32, 2e-5);
                check(double.as_ref(), family, mode, swt, |v| v, 1e-12);
            }
        }
    }
}

#[test]
fn large_dilation_on_a_short_signal() {
    // At level 25 the spacing alone is over 16 million samples.
    let x = [1.0, 0.5, -0.25, 0.0, 0.25, 0.8, -1.0];
    for make in [Osclet::make_modwt_f64, Osclet::make_swt_f64] {
        let exec = make(Arc::new(DaubechiesFamily::Db4), BorderMode::Wrap).unwrap();
        let bands = exec.multi_dwt(&x, 25).unwrap();
        let y = exec.multi_idwt(&bands).unwrap();
        for (&a, b) in x.iter().zip(y) {
            assert!((a - b).abs() < 1e-12);
        }
    }
}

#[test]
fn inverse_uses_the_requested_level_and_edited_bands() {
    let x: [f64; 31] = std::array::from_fn(|i| (i as f64).sin());
    for make in [Osclet::make_modwt_f64, Osclet::make_swt_f64] {
        let exec = make(Arc::new(DaubechiesFamily::Db3), BorderMode::Wrap).unwrap();
        let mut bands = exec.multi_dwt(&x, 3).unwrap();
        let pair = bands.levels[2].to_ref();
        let mut out = [0.; 31];
        let mut scratch = [0.; 32];
        exec.idwt_execute(&pair, &mut out, &mut scratch, 3).unwrap();
        assert_eq!(exec.idwt(&pair, 3).unwrap(), out);
        let close = |a: &[f64], b: &[f64]| {
            assert_eq!(a.len(), b.len());
            assert!(a.iter().zip(b).all(|(u, v)| (u - v).abs() < 1e-12));
        };
        close(&out, &bands.levels[1].approximations);

        for band in &mut bands.levels[..2] {
            band.approximations.fill(0.);
        }
        close(&exec.multi_idwt(&bands).unwrap(), &x);

        bands.levels[2].approximations[1] += 2.;
        bands.levels[1].details[5] -= 1.;
        let mut expected = bands.levels[2].approximations.clone();
        for (j, band) in bands.levels.iter().enumerate().rev() {
            let pair = DwtRef {
                approximations: &expected,
                details: &band.details,
            };
            exec.idwt_execute(&pair, &mut out, &mut scratch, j + 1)
                .unwrap();
            expected.copy_from_slice(&out);
        }
        close(&exec.multi_idwt(&bands).unwrap(), &expected);
    }
}

#[test]
fn inverse_validates_buffers_and_levels() {
    use crate::OscletError::*;
    let exec = Osclet::make_modwt_f32(Arc::new(DaubechiesFamily::Db2), BorderMode::Wrap).unwrap();
    let mut bands = exec.multi_dwt(&[1.; 8], 3).unwrap();
    let pair = bands.levels[0].to_ref();
    let mut out = [0.; 8];
    assert!(matches!(
        exec.idwt_execute(&pair, &mut out, &mut [0.; 7], 1),
        Err(ScratchSize(8, 7))
    ));
    assert!(matches!(exec.idwt(&pair, usize::MAX), Err(Overflow)));
    assert!(matches!(exec.multi_dwt(&out, usize::MAX), Err(Overflow)));
    bands.levels[1].details.pop();
    assert!(matches!(
        exec.multi_idwt(&bands),
        Err(ApproxDetailsNotMatches(..))
    ));
    bands.levels[1].approximations.pop();
    assert!(matches!(
        exec.multi_idwt(&bands),
        Err(ApproxSizeNotMatches(7, 8))
    ));
}
