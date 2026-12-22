use crate::{DwtExecutor, Osclet};
use num_traits::{AsPrimitive, Float};
use std::fmt::Debug;

// Keep the phases interleaved and complete each scalar pass before the next.
fn reference<T: Float + 'static>(x: &mut [T], steps: &[f64], gain: [f64; 2], inverse: bool)
where
    f64: AsPrimitive<T>,
{
    let scale = |x: &mut [T]| {
        for (i, v) in x.iter_mut().enumerate() {
            *v = *v * gain[(i % 2) ^ usize::from(inverse)].as_();
        }
    };
    if inverse {
        scale(x);
    }

    // The original kernels use the baseline arithmetic at mirrored endpoints.
    let baseline_fma = cfg!(any(
        target_arch = "aarch64",
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "fma"
        )
    ));
    let interior_fma = baseline_fma;
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "sse"))]
    let interior_fma = interior_fma && !std::is_x86_feature_detected!("sse4.2");
    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    let interior_fma = interior_fma
        || (std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"));
    let n = x.len();
    for pass in 0..steps.len() {
        let k = if inverse {
            steps.len() - 1 - pass
        } else {
            pass
        };
        let c: T = (if inverse { -steps[k] } else { steps[k] }).as_();
        for i in (1 - k % 2..n).step_by(2) {
            let left = if i == 0 { 1 } else { i - 1 };
            let right = if i + 1 == n { n - 2 } else { i + 1 };
            let sum = x[left] + x[right];
            let fused = if left == right {
                baseline_fma
            } else {
                interior_fma
            };
            x[i] = if fused {
                sum.mul_add(c, x[i])
            } else {
                sum * c + x[i]
            };
        }
    }
    if !inverse {
        scale(x);
    }
}

fn check<T: Float + Debug + 'static>(
    dwt: &dyn DwtExecutor<T>,
    min: usize,
    steps: &[f64],
    gain: [f64; 2],
) where
    f64: AsPrimitive<T>,
{
    let mut state = 42u32;
    let mut sample = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state as i32 as f64 / i32::MAX as f64).as_()
    };
    for n in (min..=129).chain([
        255, 256, 257, 1023, 1024, 1025, 4095, 4096, 4097, 16384, 16385,
    ]) {
        let mut x: Vec<T> = (0..n).map(|_| sample()).collect();
        let mut a = vec![T::nan(); n.div_ceil(2)];
        let mut d = vec![T::nan(); n / 2];
        dwt.execute_forward(&x, &mut a, &mut d).unwrap();
        reference(&mut x, steps, gain, false);
        for (i, &expected) in x.iter().enumerate() {
            let got = if i % 2 == 0 { a[i / 2] } else { d[i / 2] };
            assert_eq!(got, expected, "forward n={n} i={i}");
        }

        // Supply unrelated coefficients so paired forward/inverse errors cannot cancel.
        a.fill_with(&mut sample);
        d.fill_with(&mut sample);
        for (i, v) in x.iter_mut().enumerate() {
            *v = if i % 2 == 0 { a[i / 2] } else { d[i / 2] };
        }
        reference(&mut x, steps, gain, true);
        let mut out = vec![T::nan(); n];
        dwt.execute_inverse(&a, &d, &mut out).unwrap();
        for i in 0..n {
            assert_eq!(out[i], x[i], "inverse n={n} i={i}");
        }
    }
}

#[test]
fn cdf97_matches_scalar() {
    let steps = [
        -1.5861343420693648,
        -0.0529801185718856,
        0.8829110755411875,
        0.4435068520511142,
    ];
    let gain = [1.1496043988602418, 0.86986445162478079];
    check(&*Osclet::make_cdf97_f32(), 4, &steps, gain);
    check(&*Osclet::make_cdf97_f64(), 4, &steps, gain);
}

#[test]
fn cdf53_matches_scalar() {
    let steps = [-0.5, 0.25];
    check(&*Osclet::make_cdf53_f32(), 3, &steps, [1.; 2]);
    check(&*Osclet::make_cdf53_f64(), 3, &steps, [1.; 2]);
}
