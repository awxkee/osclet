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
use crate::{
    BorderMode, DaubechiesFamily, MoDwtExecutor, MultiDwt, Osclet, OscletError, ThresholdRule,
    modwt_border_length, modwt_max_level, universal_threshold,
};
use std::sync::Arc;

type Executor = Arc<dyn MoDwtExecutor<f64> + Send + Sync>;

/// The same filter as MODWT and as SWT.
fn executors(family: DaubechiesFamily, mode: BorderMode) -> [Executor; 2] {
    [Osclet::make_modwt_f64, Osclet::make_swt_f64].map(|make| make(Arc::new(family), mode).unwrap())
}

/// Reproducible white Gaussian noise of deviation one.
fn noise(n: usize) -> Vec<f64> {
    let mut state = 1u64;
    let mut uniform = || {
        // SplitMix64
        state = state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let radius = (-2. * (1. - uniform()).ln()).sqrt();
            radius * (std::f64::consts::TAU * uniform()).cos()
        })
        .collect()
}

fn mean_square(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-11 * a.abs().max(1.), "{a} vs {b}");
}

#[test]
fn biased_values_split_the_energy() {
    let x: Vec<f64> = noise(301).iter().map(|v| v + 2.).collect();
    let [modwt, _] = executors(DaubechiesFamily::Db4, BorderMode::Wrap);
    let bands = modwt.multi_dwt(&x, 5).unwrap();
    let details: f64 = modwt
        .variance(&bands)
        .unwrap()
        .iter()
        .map(|v| v.biased)
        .sum();
    let rest = mean_square(&bands.levels[4].approximations);
    close(details + rest, mean_square(&x));
}

#[test]
fn modwt_and_swt_agree() {
    let x = noise(500);
    for family in [
        DaubechiesFamily::Db1,
        DaubechiesFamily::Db2,
        DaubechiesFamily::Db5,
    ] {
        let [a, b] = executors(family, BorderMode::Wrap).map(|exec| {
            let bands = exec.multi_dwt(&x, 5).unwrap();
            (
                exec.variance(&bands).unwrap(),
                exec.noise_sigma(&bands).unwrap(),
            )
        });
        close(a.1, b.1);
        for (a, b) in a.0.iter().zip(&b.0) {
            close(a.biased, b.biased);
            assert_eq!(a.count, b.count);
            close(a.unbiased.unwrap(), b.unbiased.unwrap());
        }
    }
}

#[test]
fn unbiased_values_ignore_the_border() {
    let x: Vec<f64> = noise(200).iter().map(|v| v + 30.).collect();
    let taps = 6;
    let wrap = executors(DaubechiesFamily::Db3, BorderMode::Wrap);
    let zeros = executors(DaubechiesFamily::Db3, BorderMode::Zeros);
    for (wrap, zeros) in wrap.iter().zip(&zeros) {
        let levels = modwt_max_level(x.len(), taps) + 1;
        let a = wrap.variance(&wrap.multi_dwt(&x, levels).unwrap()).unwrap();
        let b = zeros
            .variance(&zeros.multi_dwt(&x, levels).unwrap())
            .unwrap();
        for (j, (a, b)) in a.iter().zip(&b).enumerate() {
            assert_eq!(
                a.count,
                x.len().saturating_sub(modwt_border_length(j + 1, taps))
            );
            assert_eq!(a.count, b.count);
            // Only the level past the maximum has nothing left.
            assert_eq!(a.unbiased.is_none(), j + 1 == levels);
            if let (Some(a), Some(b)) = (a.unbiased, b.unbiased) {
                close(a, b);
            }
            assert!((a.biased - b.biased).abs() > 1e-3);
        }
    }
}

#[test]
fn unbiased_values_ignore_a_trend() {
    let x: Vec<f64> = (0..256).map(|i| 3. + 0.5 * i as f64).collect();
    for exec in executors(DaubechiesFamily::Db2, BorderMode::Wrap) {
        for level in exec.variance(&exec.multi_dwt(&x, 4).unwrap()).unwrap() {
            assert!(level.unbiased.unwrap() < 1e-16);
            assert!(level.biased > 1.);
        }
    }
}

#[test]
fn white_noise_halves_at_every_level() {
    let x: Vec<f64> = noise(1 << 16).iter().map(|v| 3. * v).collect();
    for exec in executors(DaubechiesFamily::Db4, BorderMode::Wrap) {
        let bands = exec.multi_dwt(&x, 5).unwrap();
        assert!((exec.noise_sigma(&bands).unwrap() / 3. - 1.).abs() < 0.02);
        for (j, level) in exec.variance(&bands).unwrap().iter().enumerate() {
            let expected = 9. / (2 << j) as f64;
            assert!((level.unbiased.unwrap() / expected - 1.).abs() < 0.06);
        }
    }
}

#[test]
fn single_precision_matches_double() {
    let x = noise(3000);
    let y: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let [double, _] = executors(DaubechiesFamily::Db4, BorderMode::Wrap);
    let single = Osclet::make_modwt_f32(Arc::new(DaubechiesFamily::Db4), BorderMode::Wrap).unwrap();
    let a = double.variance(&double.multi_dwt(&x, 5).unwrap()).unwrap();
    let b = single.variance(&single.multi_dwt(&y, 5).unwrap()).unwrap();
    for (a, b) in a.iter().zip(&b) {
        assert!((a.unbiased.unwrap() / b.unbiased.unwrap() - 1.).abs() < 1e-5);
    }
}

#[test]
fn denoising_agrees_and_reduces_the_error() {
    let clean: Vec<f64> = (0..2048).map(|i| (i as f64 * 0.02).sin() * 2.).collect();
    let noisy: Vec<f64> = clean
        .iter()
        .zip(noise(2048))
        .map(|(c, n)| c + 0.5 * n)
        .collect();
    let error = |x: &[f64]| {
        let difference: Vec<f64> = x.iter().zip(&clean).map(|(x, c)| x - c).collect();
        mean_square(&difference)
    };
    for rule in [ThresholdRule::Soft, ThresholdRule::Hard] {
        let [a, b] = executors(DaubechiesFamily::Db4, BorderMode::Wrap).map(|exec| {
            let mut bands = exec.multi_dwt(&noisy, 5).unwrap();
            let sigma = exec.noise_sigma(&bands).unwrap();
            let threshold = universal_threshold(sigma, noisy.len());
            exec.shrink(&mut bands, threshold, rule).unwrap();
            exec.multi_idwt(&bands).unwrap()
        });
        a.iter().zip(&b).for_each(|(&a, &b)| close(a, b));
        assert!(error(&a) < 0.15 * error(&noisy));
    }
}

#[test]
fn rejects_invalid_bands() {
    for exec in executors(DaubechiesFamily::Db4, BorderMode::Wrap) {
        let mut none = MultiDwt { levels: Vec::new() };
        assert!(exec.variance(&none).unwrap().is_empty());
        assert!(exec.shrink(&mut none, 1., ThresholdRule::Soft).is_ok());
        assert!(matches!(
            exec.noise_sigma(&none),
            Err(OscletError::ZeroedBaseSize)
        ));

        let mut bands = exec.multi_dwt(&noise(32), 3).unwrap();
        bands.levels[2].details.pop();
        let before = bands.levels[0].details.clone();
        assert!(exec.variance(&bands).is_err());
        assert!(exec.noise_sigma(&bands).is_err());
        assert!(exec.shrink(&mut bands, 1., ThresholdRule::Hard).is_err());
        // A rejected call leaves every band as it was.
        assert_eq!(bands.levels[0].details, before);
    }
}
