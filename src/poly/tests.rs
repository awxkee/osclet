//! Reference-value tests (pywt) ported from the former per-tap implementations.
#![allow(clippy::approx_constant)]
use crate::coiflet::CoifletFamily;
use crate::poly::PolyDwt;
use crate::symlets::SymletFamily;
use crate::util::{dwt_length, idwt_length};
use crate::{
    BorderMode, DaubechiesFamily, DwtForwardExecutor, DwtInverseExecutor, WaveletFilterProvider,
};

fn check_reused_scratch<T: Copy + Into<f64>>(
    exec: &dyn crate::DwtExecutor<T>,
    family: DaubechiesFamily,
    mode: BorderMode,
    cast: fn(f64) -> T,
    tolerance: f64,
) {
    let taps: Vec<f64> = family.get_wavelet().into_owned();
    let l = taps.len();
    let mut scratch = Vec::new();
    // Sweep interior lengths across SIMD block sizes, changing the signal
    // between calls so that stale padding from either end is observable.
    for n in (l..l + 34).chain([127, 128, 129]) {
        let input: Vec<T> = (0..n)
            .map(|i| cast((((i * i + 47 * i + 17 * n) % 251) as f64 - 125.0) / 128.0))
            .collect();
        let sample = |p: isize| -> f64 {
            // n >= l, so even the outermost tap needs at most one reflection.
            let n = n as isize;
            let index = match mode {
                _ if (0..n).contains(&p) => p,
                BorderMode::Wrap => p.rem_euclid(n),
                BorderMode::Clamp => p.clamp(0, n - 1),
                BorderMode::Zeros => return 0.0,
                BorderMode::Reflect if p < 0 => -1 - p,
                BorderMode::Reflect => 2 * n - 1 - p,
                BorderMode::Reflect101 if p < 0 => -p,
                BorderMode::Reflect101 => 2 * n - 2 - p,
            };
            input[index as usize].into()
        };
        let check = |band: &str, i: usize, got: T, want: f64| {
            let got: f64 = got.into();
            assert!(
                (got - want).abs() <= tolerance * (1.0 + want.abs()),
                "{family:?} {mode} n={n} {band}[{i}] got {got}, expected {want}"
            );
        };
        let half = (n + l - 1) / 2;
        let mut a = vec![cast(f64::NAN); half];
        let mut d = a.clone();
        let required = exec.required_scratch_size(n);
        if matches!(family, DaubechiesFamily::Db1 | DaubechiesFamily::Db2) {
            assert_eq!(required, 0);
        }
        scratch.resize(required, cast(f64::NAN));
        exec.execute_forward_with_scratch(&input, &mut a, &mut d, &mut scratch)
            .unwrap();
        for i in 0..half {
            let (mut low, mut high) = (0.0, 0.0);
            for (j, &c) in taps.iter().enumerate() {
                let x = sample((2 * i + j) as isize - (l - 2) as isize);
                low += x * c;
                high += x * taps[l - 1 - j] * if j % 2 == 0 { 1.0 } else { -1.0 };
            }
            check("low", i, a[i], low);
            check("high", i, d[i], high);
        }
        // An odd input reconstructs one additional border sample.
        let mut out = vec![cast(f64::NAN); n + n % 2];
        exec.execute_inverse(&a, &d, &mut out).unwrap();
        for (i, &v) in out.iter().enumerate() {
            check("inverse", i, v, sample(i as isize));
        }
    }
}

#[test]
fn polyphase_borders_and_tails_with_reused_scratch() {
    use BorderMode::*;
    use DaubechiesFamily::*;
    for mode in [Wrap, Clamp, Zeros, Reflect, Reflect101] {
        for family in [Db1, Db2, Db4, Db7, Db10, Db17] {
            let single = crate::Osclet::make_daubechies_f32(family, mode);
            let double = crate::Osclet::make_daubechies_f64(family, mode);
            check_reused_scratch(single.as_ref(), family, mode, |v| v as f32, 3e-6);
            check_reused_scratch(double.as_ref(), family, mode, |v| v, 1e-12);
        }
    }
}

// ---- from wavelet2taps.rs ----
#[test]
fn wavelet2taps_test_db1_odd() {
    let input = vec![
        1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3, 2.5,
    ];
    let db1 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db1.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 2);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db1.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    const REFERENCE_APPROX: [f64; 9] = [
        2.121320343559643,
        4.949747468305834,
        2.121320343559643,
        0.7071067811865476,
        6.293250352560273,
        6.222539674441618,
        4.101219330881976,
        1.272792206135786,
        2.474873734152916,
    ];
    const REFERENCE_DETAILS: [f64; 9] = [
        -0.7071067811865476,
        -0.7071067811865475,
        0.7071067811865476,
        -0.7071067811865476,
        -2.899137802864845,
        -2.828427124746191,
        3.252691193458119,
        -0.5656854249492381,
        1.060660171779821,
    ];

    approx.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_APPROX[i] - x).abs() < 1e-7,
            "approx difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_APPROX[i],
            x
        );
    });
    details.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_DETAILS[i] - x).abs() < 1e-7,
            "details difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_DETAILS[i],
            x
        );
    });

    let mut reconstructed = vec![
        0.0;
        if input.len() % 2 != 0 {
            input.len() + 1
        } else {
            input.len()
        }
    ];
    db1.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-7,
                "reconstructed difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

#[test]
fn wavelet2taps_test_db1_even() {
    let input = vec![
        1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
    ];
    let db1 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db1.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 2);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db1.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    const REFERENCE_APPROX: [f64; 8] = [
        2.12132034, 4.94974747, 2.12132034, 0.70710678, 6.29325035, 6.22253967, 4.10121933,
        1.27279221,
    ];
    const REFERENCE_DETAILS: [f64; 8] = [
        -0.70710678,
        -0.70710678,
        0.70710678,
        -0.70710678,
        -2.8991378,
        -2.82842712,
        3.25269119,
        -0.56568542,
    ];

    approx.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_APPROX[i] - x).abs() < 1e-7,
            "approx difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_APPROX[i],
            x
        );
    });
    details.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_DETAILS[i] - x).abs() < 1e-7,
            "details difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_DETAILS[i],
            x
        );
    });

    let mut reconstructed = vec![0.0; idwt_length(approx.len(), 2)];
    db1.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-7,
                "reconstructed difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

// ---- from wavelet4taps.rs ----
#[test]
fn wavelet4taps_test_db2_odd() {
    let input = vec![
        1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3, 2.5,
    ];
    let db2 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db2.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 4);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db2.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    const REFERENCE_APPROX: [f64; 10] = [
        2.68446737, 2.31078903, 5.11383217, 1.67303261, 0.53329969, 6.3061913, 7.60071774,
        2.95715649, 1.7599028, 2.10398276,
    ];
    const REFERENCE_DETAILS: [f64; 10] = [
        -8.58001572e-01,
        1.00000000e-16,
        -9.47343455e-02,
        -9.65925826e-01,
        -1.35576367e+00,
        -2.85084151e+00,
        2.31500342e+00,
        -1.01700947e+00,
        1.25223606e+00,
        -3.23523806e-01,
    ];

    approx.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_APPROX[i] - x).abs() < 1e-7,
            "approx difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_APPROX[i],
            x
        );
    });
    details.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_DETAILS[i] - x).abs() < 1e-7,
            "details difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_DETAILS[i],
            x
        );
    });

    let mut reconstructed = vec![
        0.0;
        if input.len() % 2 != 0 {
            input.len() + 1
        } else {
            input.len()
        }
    ];
    db2.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-7,
                "reconstructed difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

#[test]
fn wavelet4taps_test_db2_even() {
    let input = vec![
        1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
    ];
    let db4 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db2.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 4);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db4.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    const REFERENCE_APPROX: [f64; 9] = [
        1.29427747, 2.31078903, 5.11383217, 1.67303261, 0.53329969, 6.3061913, 7.60071774,
        2.95715649, 1.29427747,
    ];
    const REFERENCE_DETAILS: [f64; 9] = [
        -4.85501312e-01,
        1.00000000e-16,
        -9.47343455e-02,
        -9.65925826e-01,
        -1.35576367e+00,
        -2.85084151e+00,
        2.31500342e+00,
        -1.01700947e+00,
        -4.85501312e-01,
    ];

    approx.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_APPROX[i] - x).abs() < 1e-7,
            "approx difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_APPROX[i],
            x
        );
    });
    details.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_DETAILS[i] - x).abs() < 1e-7,
            "details difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_DETAILS[i],
            x
        );
    });

    let mut reconstructed = vec![
        0.0;
        if input.len() % 2 != 0 {
            input.len() + 1
        } else {
            input.len()
        }
    ];
    db4.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-7,
                "reconstructed difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

#[test]
fn wavelet4taps_test_sym2_even() {
    let input = vec![
        1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
    ];
    let db4 = PolyDwt::new(BorderMode::Wrap, SymletFamily::Sym2.get_wavelet().as_ref());
    let out_length = dwt_length(input.len(), 4);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db4.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    const REFERENCE_APPROX: [f64; 9] = [
        1.29427747, 2.31078903, 5.11383217, 1.67303261, 0.53329969, 6.3061913, 7.60071774,
        2.95715649, 1.29427747,
    ];
    const REFERENCE_DETAILS: [f64; 9] = [
        -4.85501312e-01,
        1.00000000e-16,
        -9.47343455e-02,
        -9.65925826e-01,
        -1.35576367e+00,
        -2.85084151e+00,
        2.31500342e+00,
        -1.01700947e+00,
        -4.85501312e-01,
    ];

    approx.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_APPROX[i] - x).abs() < 1e-7,
            "approx difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_APPROX[i],
            x
        );
    });
    details.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_DETAILS[i] - x).abs() < 1e-7,
            "details difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_DETAILS[i],
            x
        );
    });

    let mut reconstructed = vec![
        0.0;
        if input.len() % 2 != 0 {
            input.len() + 1
        } else {
            input.len()
        }
    ];
    db4.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-7,
                "reconstructed difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

// ---- from wavelet6taps.rs ----
#[test]
fn wavelet6taps_test_db3_odd() {
    let input = vec![
        1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3, 2.5,
    ];
    let db3 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db3.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 6);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db3.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    const REFERENCE_APPROX: [f64; 11] = [
        0.8483726, 2.5241373, 2.65038574, 5.04554797, 1.36113344, 1.0534151, 5.85968077,
        8.27594493, 2.09006931, 2.1647733, 1.88197732,
    ];
    const REFERENCE_DETAILS: [f64; 11] = [
        -1.11980127,
        0.29462366,
        -0.75732176,
        -0.61512612,
        -0.52980262,
        -3.42034085,
        1.36890244,
        -0.37564252,
        1.25365344,
        -0.05294689,
        1.08607739,
    ];

    approx.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_APPROX[i] - x).abs() < 1e-7,
            "approx difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_APPROX[i],
            x
        );
    });
    details.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_DETAILS[i] - x).abs() < 1e-7,
            "details difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_DETAILS[i],
            x
        );
    });

    let mut reconstructed = vec![0.0; idwt_length(approx.len(), 6)];
    db3.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-7,
                "reconstructed difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

#[test]
fn wavelet6taps_test_db3_even() {
    let input = vec![
        1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
    ];
    let db3 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db3.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 6);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db3.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    const REFERENCE_APPROX: [f64; 10] = [
        2.25345752, 1.28973105, 2.65038574, 5.04554797, 1.36113344, 1.0534151, 5.85968077,
        8.27594493, 2.25345752, 1.28973105,
    ];
    const REFERENCE_DETAILS: [f64; 10] = [
        -0.28935438,
        0.16391309,
        -0.75732176,
        -0.61512612,
        -0.52980262,
        -3.42034085,
        1.36890244,
        -0.37564252,
        -0.28935438,
        0.16391309,
    ];

    approx.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_APPROX[i] - x).abs() < 1e-7,
            "approx difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_APPROX[i],
            x
        );
    });
    details.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_DETAILS[i] - x).abs() < 1e-7,
            "details difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_DETAILS[i],
            x
        );
    });

    let mut reconstructed = vec![0.0; idwt_length(approx.len(), 6)];
    db3.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-7,
                "reconstructed difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

#[test]
fn wavelet6taps_test_coif1_even() {
    let input = vec![
        1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
    ];
    let db3 = PolyDwt::new(
        BorderMode::Wrap,
        CoifletFamily::Coif1.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 6);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db3.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    const REFERENCE_APPROX: [f64; 10] = [
        0.64709521, 1.74438159, 4.53911719, 3.20774595, 0.30097675, 4.61093707, 6.14348133,
        6.59556141, 0.64709521, 1.74438159,
    ];
    const REFERENCE_DETAILS: [f64; 10] = [
        -0.47031852,
        0.07106881,
        -1.37735608,
        0.23385359,
        0.47256556,
        -3.26886672,
        -2.2968896,
        2.18117025,
        -0.47031852,
        0.07106881,
    ];

    approx.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_APPROX[i] - x).abs() < 1e-7,
            "approx difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_APPROX[i],
            x
        );
    });
    details.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_DETAILS[i] - x).abs() < 1e-7,
            "details difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_DETAILS[i],
            x
        );
    });

    let mut reconstructed = vec![0.0; idwt_length(approx.len(), 6)];
    db3.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-7,
                "reconstructed difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

// ---- from wavelet8taps.rs ----
#[test]
fn wavelet8taps_test_db8_odd() {
    let input = vec![
        1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3, 2.5,
    ];
    let db4 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db4.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 8);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db4.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    const REFERENCE_APPROX: [f64; 12] = [
        5.40180316, 1.17674293, 2.27895053, 3.08695254, 4.82517499, 0.91029972, 1.96020043,
        5.58301587, 8.40990105, 1.50316223, 2.42249936, 1.81502786,
    ];
    const REFERENCE_DETAILS: [f64; 12] = [
        -1.48628267,
        0.41816403,
        -1.0992322,
        -0.15292615,
        -0.32731146,
        -3.79371528,
        0.7310401,
        0.56575684,
        0.75931276,
        0.22144916,
        0.66611246,
        -0.09543936,
    ];

    approx.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_APPROX[i] - x).abs() < 1e-7,
            "approx difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_APPROX[i],
            x
        );
    });
    details.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_DETAILS[i] - x).abs() < 1e-7,
            "details difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_DETAILS[i],
            x
        );
    });

    let mut reconstructed = vec![0.0; idwt_length(approx.len(), 8)];
    db4.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-7,
                "reconstructed difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

#[test]
fn wavelet8taps_test_db8_even() {
    let input = vec![
        1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
    ];
    let db4 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db4.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 8);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db4.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    const REFERENCE_APPROX: [f64; 11] = [
        8.34997913, 1.83684144, 1.23683239, 3.08695254, 4.82517499, 0.91029972, 1.96020043,
        5.58301587, 8.34997913, 1.83684144, 1.23683239,
    ];
    const REFERENCE_DETAILS: [f64; 11] = [
        -0.54333491,
        0.1170128,
        -1.05129466,
        -0.15292615,
        -0.32731146,
        -3.79371528,
        0.7310401,
        0.56575684,
        -0.54333491,
        0.1170128,
        -1.05129466,
    ];

    approx.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_APPROX[i] - x).abs() < 1e-7,
            "approx difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_APPROX[i],
            x
        );
    });
    details.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_DETAILS[i] - x).abs() < 1e-7,
            "details difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_DETAILS[i],
            x
        );
    });

    let mut reconstructed = vec![0.0; idwt_length(approx.len(), 8)];
    db4.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-7,
                "reconstructed difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

#[test]
fn wavelet8taps_test_db8_even_big() {
    let data_length = 86;
    let mut input = vec![0.; data_length];
    for i in 0..data_length {
        input[i] = i as f32 / data_length as f32;
    }
    let db4 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db4.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 8);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db4.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    let mut reconstructed = vec![0.0; idwt_length(approx.len(), 8)];
    db4.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-3,
                "reconstructed difference expected to be < 1e-3, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

// ---- from wavelet10taps.rs ----
#[test]
fn wavelet10taps_test_db5_odd() {
    let input = vec![
        1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3, 2.5,
    ];
    let db4 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db5.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 10);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db4.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    const REFERENCE_APPROX: [f64; 13] = [
        7.76308732, 4.31346037, 1.56478564, 2.0152442, 3.56281138, 4.58718134, 0.3541704,
        2.85175073, 5.65669193, 8.10768146, 1.19172576, 2.51812658, 1.90731395,
    ];
    const REFERENCE_DETAILS: [f64; 13] = [
        -1.63683102,
        0.4689461,
        -1.17579949,
        0.13929415,
        -0.43849194,
        -3.73867239,
        0.17971352,
        1.34570881,
        0.03313086,
        0.65749801,
        0.28165624,
        0.29616734,
        0.48934456,
    ];

    approx.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_APPROX[i] - x).abs() < 1e-5,
            "approx difference expected to be < 1e-5, but values were ref {}, derived {}",
            REFERENCE_APPROX[i],
            x
        );
    });
    details.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_DETAILS[i] - x).abs() < 1e-5,
            "details difference expected to be < 1e-5, but values were ref {}, derived {}",
            REFERENCE_DETAILS[i],
            x
        );
    });

    let mut reconstructed = vec![0.0; idwt_length(approx.len(), 10)];
    db4.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-5,
                "reconstructed difference expected to be < 1e-5, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

#[test]
fn wavelet10taps_test_db5_even() {
    let input = vec![
        1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
    ];
    let db5 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db5.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 10);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db5.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    const REFERENCE_APPROX: [f64; 12] = [
        5.67889878, 7.9758377, 1.616079, 1.16256715, 3.56281138, 4.58718134, 0.3541704, 2.85175073,
        5.67889878, 7.9758377, 1.616079, 1.16256715,
    ];
    const REFERENCE_DETAILS: [f64; 12] = [
        -1.03271544,
        0.16927413,
        -1.06111809,
        0.12152867,
        -0.43849194,
        -3.73867239,
        0.17971352,
        1.34570881,
        -1.03271544,
        0.16927413,
        -1.06111809,
        0.12152867,
    ];

    approx.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_APPROX[i] - x).abs() < 1e-5,
            "approx difference expected to be < 1e-5, but values were ref {}, derived {}",
            REFERENCE_APPROX[i],
            x
        );
    });
    details.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_DETAILS[i] - x).abs() < 1e-5,
            "details difference expected to be < 1e-5, but values were ref {}, derived {}",
            REFERENCE_DETAILS[i],
            x
        );
    });

    let mut reconstructed = vec![0.0; idwt_length(approx.len(), 10)];
    db5.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-5,
                "reconstructed difference expected to be < 1e-5, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

#[test]
fn wavelet10taps_test_db5_even_big() {
    let data_length = 86;
    let mut input = vec![0.; data_length];
    for i in 0..data_length {
        input[i] = i as f32 / data_length as f32;
    }
    let db4 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db5.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 10);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db4.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    let mut reconstructed = vec![0.0; idwt_length(approx.len(), 10)];
    db4.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-5,
                "reconstructed difference expected to be < 1e-5, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

// ---- from wavelet12taps.rs ----
#[test]
fn wavelet12taps_test_db6_odd() {
    let input = vec![
        1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3, 2.5,
    ];
    let db4 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db6.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 12);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db4.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    const REFERENCE_APPROX: [f64; 14] = [
        4.84994058,
        8.33313622,
        3.34414304,
        1.93194666,
        1.79287863,
        3.99279204,
        4.36571463,
        -0.10632014,
        3.49224622,
        6.06109206,
        7.4732367,
        1.1238786,
        2.46569841,
        2.15261755,
    ];
    const REFERENCE_DETAILS: [f64; 14] = [
        -1.42520254,
        0.36472228,
        -1.08190245,
        0.19274396,
        -0.57938398,
        -3.35136629,
        -0.47340917,
        1.88452864,
        -0.588979,
        1.1753127,
        -0.08996084,
        0.67678864,
        0.26439685,
        1.33359115,
    ];

    approx.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_APPROX[i] - x).abs() < 1e-5,
            "approx difference expected to be < 1e-5, but values were ref {}, derived {}",
            REFERENCE_APPROX[i],
            x
        );
    });
    details.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_DETAILS[i] - x).abs() < 1e-5,
            "details difference expected to be < 1e-5, but values were ref {}, derived {}",
            REFERENCE_DETAILS[i],
            x
        );
    });

    let mut reconstructed = vec![0.0; idwt_length(approx.len(), 12)];
    db4.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-5,
                "reconstructed difference expected to be < 1e-5, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

#[test]
fn wavelet12taps_test_db6_even() {
    let input = vec![
        1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
    ];
    let db5 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db6.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 12);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db5.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    const REFERENCE_APPROX: [f64; 13] = [
        3.48400304,
        6.11271891,
        7.31500174,
        1.51528892,
        1.11009737,
        3.99279204,
        4.36571463,
        -0.10632014,
        3.48400304,
        6.11271891,
        7.31500174,
        1.51528892,
        1.11009737,
    ];
    const REFERENCE_DETAILS: [f64; 13] = [
        -1.44245557,
        0.33438642,
        -0.98263644,
        0.14896913,
        -0.57278943,
        -3.35136629,
        -0.47340917,
        1.88452864,
        -1.44245557,
        0.33438642,
        -0.98263644,
        0.14896913,
        -0.57278943,
    ];

    approx.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_APPROX[i] - x).abs() < 1e-5,
            "approx difference expected to be < 1e-5, but values were ref {}, derived {}",
            REFERENCE_APPROX[i],
            x
        );
    });
    details.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_DETAILS[i] - x).abs() < 1e-5,
            "details difference expected to be < 1e-5, but values were ref {}, derived {}",
            REFERENCE_DETAILS[i],
            x
        );
    });

    let mut reconstructed = vec![0.0; idwt_length(approx.len(), 12)];
    db5.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-5,
                "reconstructed difference expected to be < 1e-5, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

#[test]
fn wavelet12taps_test_db6_even_big() {
    let data_length = 86;
    let mut input = vec![0.; data_length];
    for i in 0..data_length {
        input[i] = i as f32 / data_length as f32;
    }
    let db6 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db6.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 12);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db6.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    let mut reconstructed = vec![0.0; idwt_length(approx.len(), 12)];
    db6.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-5,
                "reconstructed difference expected to be < 1e-5, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

// ---- from wavelet16taps.rs ----
#[test]
fn wavelet16taps_test_db8_odd() {
    let input = vec![
        1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3, 2.5, 5.1,
        0.5, 0.6, 0.5,
    ];

    let db8 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db8.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 16);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db8.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    const REFERENCE_APPROX: [f64; 18] = [
        5.0284267712823505,
        8.541490130983899,
        1.9934790471164194,
        2.333844690825454,
        4.506488742584248,
        0.9811126491855129,
        1.0171300022100558,
        4.59743726177117,
        3.6575696466567176,
        -0.1642348305647749,
        3.974315145990313,
        7.189070703036446,
        6.2502770929916815,
        0.1407324473575215,
        4.960922595291658,
        2.3705953140504503,
        0.502497757811914,
        2.77235543211178,
    ];
    const REFERENCE_DETAILS: [f64; 18] = [
        -1.0840275905588241,
        0.45372515952711434,
        -0.7922888215418205,
        -0.1891602885685358,
        -0.4587880839845288,
        -2.392006887002547,
        -1.9956755891867481,
        2.4874710348921214,
        -1.2482576077146206,
        -1.371344951587655,
        -0.8335157086113016,
        0.32967560099755683,
        0.1852242463136476,
        0.7904451976777772,
        -0.06646607760682827,
        1.050248702399062,
        3.62357438049428,
        -1.3109650760645661,
    ];

    approx.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_APPROX[i] - x).abs() < 1e-5,
            "approx difference expected to be < 1e-5, but values were ref {}, derived {}",
            REFERENCE_APPROX[i],
            x
        );
    });
    details.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_DETAILS[i] - x).abs() < 1e-5,
            "details difference expected to be < 1e-5, but values were ref {}, derived {}",
            REFERENCE_DETAILS[i],
            x
        );
    });

    let mut reconstructed = vec![0.0; idwt_length(approx.len(), 16)];
    db8.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-5,
                "reconstructed difference expected to be < 1e-5, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

#[test]
fn wavelet16taps_test_db8_even() {
    let input = vec![
        1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3, 6.5, 1.23,
    ];

    let db8 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db8.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 16);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db8.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    const REFERENCE_APPROX: [f64; 16] = [
        -0.1820269500881618,
        3.9947444538407444,
        7.29633393733095,
        5.742896296102855,
        1.1839137971766258,
        5.394627310820256,
        1.5665797328118078,
        4.59743726177117,
        3.6607260794370826,
        -0.1820269500881618,
        3.9947444538407444,
        7.29633393733095,
        5.742896296102855,
        1.1839137971766258,
        5.394627310820256,
        1.5665797328118078,
    ];
    const REFERENCE_DETAILS: [f64; 16] = [
        3.6650183488164876,
        -2.065110756232226,
        0.2719729833884861,
        -0.5029963198341018,
        -0.4108687969580707,
        -2.390762763838438,
        -1.9968617802797932,
        2.4874710348921214,
        0.21381806542339166,
        3.6650183488164876,
        -2.065110756232226,
        0.2719729833884861,
        -0.5029963198341018,
        -0.4108687969580707,
        -2.390762763838438,
        -1.9968617802797932,
    ];

    approx.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_APPROX[i] - x).abs() < 1e-5,
            "approx difference expected to be < 1e-5, but values were ref {}, derived {}",
            REFERENCE_APPROX[i],
            x
        );
    });
    details.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_DETAILS[i] - x).abs() < 1e-5,
            "details difference expected to be < 1e-5, but values were ref {}, derived {}",
            REFERENCE_DETAILS[i],
            x
        );
    });

    let mut reconstructed = vec![0.0; idwt_length(approx.len(), 16)];
    db8.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-5,
                "reconstructed difference expected to be < 1e-5, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

#[test]
fn wavelet16taps_test_db8_even_big() {
    let data_length = 86;
    let mut input = vec![0.; data_length];
    for i in 0..data_length {
        input[i] = i as f32 / data_length as f32;
    }
    let db8 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db8.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 16);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db8.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    let mut reconstructed = vec![0.0; idwt_length(approx.len(), 16)];
    db8.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-5,
                "reconstructed difference expected to be < 1e-5, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

// ---- from wavelet_n_taps.rs ----
#[test]
fn wavelet_n_taps_test_db6_odd() {
    let input = vec![
        1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3, 2.5,
    ];
    let db4 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db6.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 12);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db4.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    const REFERENCE_APPROX: [f64; 14] = [
        4.84994058,
        8.33313622,
        3.34414304,
        1.93194666,
        1.79287863,
        3.99279204,
        4.36571463,
        -0.10632014,
        3.49224622,
        6.06109206,
        7.4732367,
        1.1238786,
        2.46569841,
        2.15261755,
    ];
    const REFERENCE_DETAILS: [f64; 14] = [
        -1.42520254,
        0.36472228,
        -1.08190245,
        0.19274396,
        -0.57938398,
        -3.35136629,
        -0.47340917,
        1.88452864,
        -0.588979,
        1.1753127,
        -0.08996084,
        0.67678864,
        0.26439685,
        1.33359115,
    ];

    approx.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_APPROX[i] - x).abs() < 1e-7,
            "approx difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_APPROX[i],
            x
        );
    });
    details.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_DETAILS[i] - x).abs() < 1e-7,
            "details difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_DETAILS[i],
            x
        );
    });

    let mut reconstructed = vec![0.0; idwt_length(approx.len(), 12)];
    db4.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-7,
                "reconstructed difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}

#[test]
fn wavelet_n_taps_test_db6_even() {
    let input = vec![
        1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 2.4, 6.5, 2.4, 6.4, 5.2, 0.6, 0.5, 1.3,
    ];
    let db4 = PolyDwt::new(
        BorderMode::Wrap,
        DaubechiesFamily::Db6.get_wavelet().as_ref(),
    );
    let out_length = dwt_length(input.len(), 12);
    let mut approx = vec![0.0; out_length];
    let mut details = vec![0.0; out_length];
    db4.execute_forward(&input, &mut approx, &mut details)
        .unwrap();

    const REFERENCE_APPROX: [f64; 13] = [
        3.48400304,
        6.11271891,
        7.31500174,
        1.51528892,
        1.11009737,
        3.99279204,
        4.36571463,
        -0.10632014,
        3.48400304,
        6.11271891,
        7.31500174,
        1.51528892,
        1.11009737,
    ];
    const REFERENCE_DETAILS: [f64; 13] = [
        -1.44245557,
        0.33438642,
        -0.98263644,
        0.14896913,
        -0.57278943,
        -3.35136629,
        -0.47340917,
        1.88452864,
        -1.44245557,
        0.33438642,
        -0.98263644,
        0.14896913,
        -0.57278943,
    ];
    approx.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_APPROX[i] - x).abs() < 1e-7,
            "approx difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_APPROX[i],
            x
        );
    });
    details.iter().enumerate().for_each(|(i, x)| {
        assert!(
            (REFERENCE_DETAILS[i] - x).abs() < 1e-7,
            "details difference expected to be < 1e-7, but values were ref {}, derived {}",
            REFERENCE_DETAILS[i],
            x
        );
    });

    let mut reconstructed = vec![0.0; idwt_length(approx.len(), 12)];
    db4.execute_inverse(&approx, &details, &mut reconstructed)
        .unwrap();
    reconstructed.iter().take(input.len()).enumerate().for_each(|(i, x)| {
            assert!(
                (input[i] - x).abs() < 1e-7,
                "reconstructed difference expected to be < 1e-7, but values were ref {}, derived {}",
                input[i],
                x
            );
        });
}
