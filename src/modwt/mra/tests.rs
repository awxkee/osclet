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
    BorderMode, DaubechiesFamily, MoDwtExecutor, Mra, MultiDwt, Osclet, OscletError,
    WaveletFilterProvider, modwt_border_length, modwt_max_level,
};
use std::sync::Arc;

const MODES: [BorderMode; 5] = [
    BorderMode::Clamp,
    BorderMode::Wrap,
    BorderMode::Reflect,
    BorderMode::Reflect101,
    BorderMode::Zeros,
];

type Executor = Arc<dyn MoDwtExecutor<f64> + Send + Sync>;

fn executors(family: DaubechiesFamily, mode: BorderMode) -> [Executor; 2] {
    [Osclet::make_modwt_f64, Osclet::make_swt_f64].map(|make| make(Arc::new(family), mode).unwrap())
}

fn signal(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (i as f64 * 0.37).sin() + ((i * i) % 13) as f64 * 0.1 + 0.02 * i as f64)
        .collect()
}

fn sum(mra: &Mra<f64>) -> Vec<f64> {
    let mut total = mra.smooth.clone();
    for detail in &mra.details {
        assert_eq!(detail.len(), total.len());
        total.iter_mut().zip(detail).for_each(|(t, d)| *t += d);
    }
    total
}

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).abs() < 1e-10, "sample {i}: {a} vs {b}");
    }
}

fn energy(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum()
}

/// Inverse of a single band. Index `levels.len()` selects the approximation.
fn isolated(exec: &Executor, x: &[f64], levels: usize, keep: usize) -> Vec<f64> {
    let mut bands = exec.multi_dwt(x, levels).unwrap();
    for (j, band) in bands.levels.iter_mut().enumerate() {
        if j != keep {
            band.details.fill(0.);
        }
        if keep != levels {
            band.approximations.fill(0.);
        }
    }
    exec.multi_idwt(&bands).unwrap()
}

#[test]
fn components_match_isolated_inverses() {
    for mode in MODES {
        for family in [DaubechiesFamily::Db1, DaubechiesFamily::Db4] {
            for exec in executors(family, mode) {
                for (n, levels) in [(1, 2), (5, 3), (64, 1), (131, 4), (300, 5)] {
                    let x = signal(n);
                    let mra = exec.mra(&exec.multi_dwt(&x, levels).unwrap()).unwrap();
                    assert_eq!(mra.details.len(), levels);
                    for (j, detail) in mra.details.iter().enumerate() {
                        close(detail, &isolated(&exec, &x, levels, j));
                    }
                    close(&mra.smooth, &isolated(&exec, &x, levels, levels));
                }
            }
        }
    }
}

#[test]
fn components_restore_the_signal() {
    for exec in executors(DaubechiesFamily::Db4, BorderMode::Wrap) {
        let x = signal(257);
        let mut bands = exec.multi_dwt(&x, 5).unwrap();
        close(&sum(&exec.mra(&bands).unwrap()), &x);

        // Edited bands are split like any other.
        bands.levels[0].details.fill(0.);
        bands.levels[3].details[100] += 2.;
        let edited = exec.multi_idwt(&bands).unwrap();
        close(&sum(&exec.mra(&bands).unwrap()), &edited);
    }
}

#[test]
fn single_precision_restores_the_signal() {
    let x: Vec<f32> = signal(257).iter().map(|&v| v as f32).collect();
    for make in [Osclet::make_modwt_f32, Osclet::make_swt_f32] {
        let exec = make(Arc::new(DaubechiesFamily::Db4), BorderMode::Wrap).unwrap();
        let wrapped = exec.mra(&exec.multi_dwt(&x, 5).unwrap()).unwrap();
        for mra in [wrapped, exec.mra_mirrored(&x, 5).unwrap()] {
            for (i, x) in x.iter().enumerate() {
                let total = mra.details.iter().map(|d| d[i]).sum::<f32>() + mra.smooth[i];
                assert!((total - x).abs() < 1e-4);
            }
        }
    }
}

#[test]
fn mirrored_restores_the_signal_with_any_executor() {
    for n in [1, 2, 7, 100, 257] {
        let x = signal(n);
        let mut results = Vec::new();
        for mode in MODES {
            for (k, exec) in executors(DaubechiesFamily::Db4, mode).iter().enumerate() {
                let mra = exec.mra_mirrored(&x, 4).unwrap();
                close(&sum(&mra), &x);
                results.push((k, mra));
            }
        }
        // The executor's own border mode has no influence.
        for (k, mra) in &results {
            for (a, b) in mra.details.iter().zip(&results[*k].1.details) {
                close(a, b);
            }
        }
    }
}

#[test]
fn mirrored_avoids_the_jump_between_the_ends() {
    let x: Vec<f64> = (0..256).map(|i| i as f64).collect();
    for exec in executors(DaubechiesFamily::Db2, BorderMode::Wrap) {
        let wrapped = exec.mra(&exec.multi_dwt(&x, 3).unwrap()).unwrap();
        let mirrored = exec.mra_mirrored(&x, 3).unwrap();
        for (w, m) in wrapped.details.iter().zip(&mirrored.details) {
            assert!(energy(m) < 0.01 * energy(w));
        }
    }
}

/// Squared gain of the normalized low-pass filter. Shifting the frequency by
/// one half gives the high-pass filter.
fn low_pass_gain(taps: &[f64], frequency: f64) -> f64 {
    let (re, im) = taps
        .iter()
        .enumerate()
        .fold((0., 0.), |(re, im), (k, tap)| {
            let angle = std::f64::consts::TAU * frequency * k as f64;
            (re + tap * angle.cos(), im + tap * angle.sin())
        });
    (re * re + im * im) / 2.
}

#[test]
fn sine_keeps_its_phase_and_lands_in_its_octave() {
    let family = DaubechiesFamily::Db8;
    let taps: Vec<f64> = family.get_wavelet().into_owned();
    for octave in 1..=5 {
        // The middle of the band of this level, with a whole number of cycles.
        let frequency = 0.75 / (1 << octave) as f64;
        let x: Vec<f64> = (0..1024)
            .map(|i| (std::f64::consts::TAU * frequency * i as f64).sin())
            .collect();
        for exec in executors(family, BorderMode::Wrap) {
            let mra = exec.mra(&exec.multi_dwt(&x, 6).unwrap()).unwrap();
            // Analysis followed by synthesis squares each gain and cancels
            // the delay, so every component is the input times a real factor.
            let mut low = 1.;
            for (j, detail) in mra.details.iter().enumerate() {
                let dilated = frequency * (1 << j) as f64;
                let gain = low * low_pass_gain(&taps, dilated + 0.5);
                low *= low_pass_gain(&taps, dilated);
                close(detail, &x.iter().map(|v| gain * v).collect::<Vec<_>>());
                assert_eq!(gain > 0.5, j + 1 == octave);
            }
            close(&mra.smooth, &x.iter().map(|v| low * v).collect::<Vec<_>>());
        }
    }
}

#[test]
fn border_length_is_exact() {
    let x: Vec<f64> = signal(200).iter().map(|v| 100. * v + 50.).collect();
    let [modwt, swt] = executors(DaubechiesFamily::Db2, BorderMode::Wrap);
    let [modwt_zeros, swt_zeros] = executors(DaubechiesFamily::Db2, BorderMode::Zeros);
    for (a, b) in [(modwt, modwt_zeros), (swt, swt_zeros)] {
        let a = a.mra(&a.multi_dwt(&x, 4).unwrap()).unwrap();
        let b = b.mra(&b.multi_dwt(&x, 4).unwrap()).unwrap();
        for (j, (a, b)) in a.details.iter().zip(&b.details).enumerate() {
            let border = modwt_border_length(j + 1, 4);
            let inside = border..x.len() - border;
            close(&a[inside.clone()], &b[inside]);
            for edge in [border - 1, x.len() - border] {
                assert!((a[edge] - b[edge]).abs() > 1e-6, "level {}", j + 1);
            }
        }
        let border = modwt_border_length(4, 4);
        let inside = border..x.len() - border;
        close(&a.smooth[inside.clone()], &b.smooth[inside]);
    }
}

#[test]
fn level_helpers() {
    assert_eq!(modwt_max_level(0, 8), 0);
    assert_eq!(modwt_max_level(7, 8), 0);
    assert_eq!(modwt_max_level(8, 8), 1);
    for taps in [2, 4, 8, 20] {
        for n in taps..2000 {
            let level = modwt_max_level(n, taps);
            assert!(modwt_border_length(level, taps) < n);
            assert!(modwt_border_length(level + 1, taps) >= n);
        }
    }
    assert_eq!(modwt_border_length(0, 8), modwt_border_length(1, 8));
    assert_eq!(modwt_border_length(usize::MAX, 8), usize::MAX);
}

#[test]
fn rejects_invalid_input() {
    for exec in executors(DaubechiesFamily::Db4, BorderMode::Wrap) {
        let empty = exec.mra(&MultiDwt { levels: Vec::new() }).unwrap();
        assert!(empty.details.is_empty() && empty.smooth.is_empty());
        let mut bands = exec.multi_dwt(&signal(32), 3).unwrap();
        bands.levels[1].details.pop();
        assert!(matches!(
            exec.mra(&bands),
            Err(OscletError::ApproxDetailsNotMatches(32, 31))
        ));
        assert!(matches!(
            exec.mra_mirrored(&[], 3),
            Err(OscletError::ZeroedBaseSize)
        ));
        assert!(matches!(
            exec.mra_mirrored(&signal(32), usize::MAX),
            Err(OscletError::Overflow)
        ));
        // Zero requests one level, as in multi_dwt.
        assert_eq!(exec.mra_mirrored(&signal(32), 0).unwrap().details.len(), 1);
    }
}
