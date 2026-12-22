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

use crate::{BorderMode, DaubechiesFamily::*, DwtWorkspace, Osclet, OscletError};

#[test]
fn reuse_resize_and_edit_bands() {
    for exec in [
        Osclet::make_cdf97_f32(),
        Osclet::make_cdf53_f32(),
        Osclet::make_daubechies_f32(Db1, BorderMode::Wrap),
        Osclet::make_daubechies_f32(Db2, BorderMode::Reflect),
        Osclet::make_daubechies_f32(Db10, BorderMode::Reflect101),
        Osclet::make_daubechies_f32(Db17, BorderMode::Zeros),
    ] {
        for depth in [3, 4] {
            let mut ws = DwtWorkspace::new(exec.clone(), depth);
            for n in [127, 128, 257, 65] {
                let mut storage = None;
                for seed in [1, 2] {
                    let input: Vec<_> = (0..n)
                        .map(|i| ((37 * i + seed) % 101) as f32 / 64.0)
                        .collect();
                    let mut expected = exec.multi_dwt(&input, depth).unwrap();
                    let actual = ws.forward(&input).unwrap();
                    assert_eq!(actual.levels.len(), depth);
                    let buffers: Vec<_> = actual
                        .levels
                        .iter()
                        .map(|b| (b.approximations.as_ptr(), b.details.as_ptr()))
                        .collect();
                    if let Some(previous) = &storage {
                        assert_eq!(previous, &buffers);
                    }
                    storage = Some(buffers);
                    for (got, want) in actual.levels.iter().zip(&expected.levels) {
                        assert_eq!(got.approximations, want.approximations);
                        assert_eq!(got.details, want.details);
                    }
                    // Include the extra reconstructed sample for odd polyphase inputs.
                    let original = exec.multi_idwt(&expected.to_ref()).unwrap();
                    assert_eq!(ws.inverse().unwrap(), original);

                    // Synthesis must use all detail bands and only the deepest approximation.
                    for (i, band) in expected.levels.iter_mut().enumerate() {
                        let (a, d) = ws.level_mut(i).unwrap();
                        let k = band.details.len() / 2;
                        band.details[k] -= (i + 1) as f32;
                        band.approximations[k] += 0.5;
                        d[k] = band.details[k];
                        a[k] = band.approximations[k];
                    }
                    assert!(ws.level_mut(depth).is_none());
                    let edited = exec.multi_idwt(&expected.to_ref()).unwrap();
                    assert_ne!(original, edited);
                    for _ in 0..2 {
                        assert_eq!(ws.inverse().unwrap(), edited);
                    }
                    assert_eq!(ws.coefficients().levels.len(), depth);
                    for (got, want) in ws.coefficients().levels.iter().zip(&expected.levels) {
                        assert_eq!(got.approximations, want.approximations);
                        assert_eq!(got.details, want.details);
                    }
                }
            }
        }
    }
}

#[test]
fn zero_depth_accepts_minimum_signal_as_one_level() {
    for (exec, n) in [
        (Osclet::make_cdf53_f64(), 3),
        (Osclet::make_cdf97_f64(), 4),
        (Osclet::make_daubechies_f64(Db1, BorderMode::Wrap), 2),
        (Osclet::make_daubechies_f64(Db2, BorderMode::Wrap), 4),
    ] {
        let mut ws = DwtWorkspace::new(exec.clone(), 0);
        assert!(ws.coefficients().levels.is_empty());
        assert!(ws.level_mut(0).is_none());
        assert!(matches!(ws.inverse(), Err(OscletError::ZeroedBaseSize)));
        let x = &[1.0, -2.0, 3.0, 0.5][..n];
        assert!(ws.forward(&[]).is_err());
        assert!(ws.forward(&x[..n - 1]).is_err());
        assert_eq!(ws.forward(x).unwrap().levels.len(), 1);
        let expected = exec.multi_dwt(x, 1).unwrap();
        assert_eq!(
            ws.inverse().unwrap(),
            exec.multi_idwt(&expected.to_ref()).unwrap()
        );
    }
}

#[test]
fn recover_after_a_short_intermediate_level() {
    let mut ws = DwtWorkspace::new(Osclet::make_cdf53_i16(), 3);
    let input = [1, -4, 2, 13, 8, -1, 0, 4, 16];
    ws.forward(&input).unwrap();
    assert!(ws.forward(&input[..8]).is_err()); // 8 -> 4 -> 2 is too short.
    assert_eq!(ws.inverse().unwrap(), &input);
    ws.forward(&input).unwrap(); // 9 -> 5 -> 3 is valid.
    assert_eq!(ws.inverse().unwrap(), &input);
}
