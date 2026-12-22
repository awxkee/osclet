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
use crate::{OscletError, ThresholdRule, noise_sigma, shrink, universal_threshold};

fn shrunk<const N: usize>(mut x: [f64; N], threshold: f64, rule: ThresholdRule) -> [f64; N] {
    shrink(&mut x, threshold, rule);
    x
}

#[test]
fn shrinks_by_rule() {
    let x = [-3., -1., -0.5, 0., 0.5, 1., 3.];
    let soft = shrunk(x, 1., ThresholdRule::Soft);
    assert_eq!(soft, [-2., 0., 0., 0., 0., 0., 2.]);
    let hard = shrunk(x, 1., ThresholdRule::Hard);
    assert_eq!(hard, [-3., 0., 0., 0., 0., 0., 3.]);
}

#[test]
fn shrinks_integers() {
    let mut x = [-300i16, 7, -7, 8, 300];
    shrink(&mut x, 7, ThresholdRule::Soft);
    assert_eq!(x, [-293, 0, 0, 1, 293]);
}

#[test]
fn unusual_values() {
    let x = [-3., 0.5, 2.];
    for rule in [ThresholdRule::Soft, ThresholdRule::Hard] {
        for threshold in [0., -1., f64::NAN] {
            assert_eq!(shrunk(x, threshold, rule), x);
        }
        assert_eq!(shrunk(x, f64::INFINITY, rule), [0.; 3]);
        assert!(shrunk([f64::NAN], 1., rule)[0].is_nan());
        assert!(shrunk::<0>([], 1., rule).is_empty());
    }
}

#[test]
fn sigma_uses_the_median_magnitude() {
    let unit = 0.6744897501960817;
    let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    close(noise_sigma(&[-2. * unit]).unwrap(), 2.);
    close(noise_sigma(&[9., -2. * unit, 0.]).unwrap(), 2.);
    close(noise_sigma(&[-3. * unit, 0., 99., unit]).unwrap(), 2.);
    close(noise_sigma(&[0f32; 8]).unwrap(), 0.);
    assert!(matches!(
        noise_sigma::<f64>(&[]),
        Err(OscletError::ZeroedBaseSize)
    ));
}

#[test]
fn universal_threshold_values() {
    assert_eq!(universal_threshold(1., 0), 0.);
    assert_eq!(universal_threshold(1., 1), 0.);
    let expected = 0.5 * (2. * 1024f64.ln()).sqrt();
    assert!((universal_threshold(0.5, 1024) - expected).abs() < 1e-12);
}
