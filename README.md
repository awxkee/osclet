# Osclet

Osclet is a high-performance Rust library for Discrete Wavelet Transform (DWT), Stationary Wavelet Transform (SWT), and their inverses.
It supports f32, f64, and integer signals, with highly optimized implementations for modern architectures including ARM NEON (AArch64) and x86 SIMD (AVX/AVX2).

---

## Features

- Multi-level DWT decomposition for 1D signals (f32, f64, i16, i32).
- Inverse DWT/SWT for exact or energy-preserving reconstruction.
- Stationary Wavelet Transform (SWT) / Maximal Overlap DWT (MODWT) for shift-invariant analysis.
- Support for multiple wavelet families:
    Daubechies (db1, db2, …)
    
    Symlets
    
    Coiflets
    
    Biorthogonal

    CDF 5/3 and CDF 9/7 (integer and floating-point variants)
    
    Custom wavelets via user-provided filter coefficients.
- Border modes: zero-padding, symmetric, mirror, and circular wrap.
- Thread-safe and parallel-ready.
- Hardware-optimized using SIMD instructions:
  ARM NEON (AArch64)
  x86 AVX2/SSE
- 2D separable wavelet transforms for images with row/column decomposition.

```rust
use osclet::{BorderMode, DaubechiesFamily, Osclet};

let signal: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
let dwt_executor = Osclet::make_daubechies_f64(DaubechiesFamily::Db4, BorderMode::Wrap);

let dwt = dwt_executor.dwt(&signal, 1).unwrap();
println!("Approximation coefficients: {:?}", dwt.approximations);
println!("Detail coefficients: {:?}", dwt.details);
```

## Repeated multilevel transforms

`DwtWorkspace` reuses the coefficient and reconstruction buffers between calls.
The built-in floating-point polyphase and CDF executors process another signal
of the same length without heap allocations. Changing the input length rebuilds
the buffers. Each forward call replaces the stored coefficients.

```rust
use osclet::{DwtWorkspace, Osclet};

let mut workspace = DwtWorkspace::new(Osclet::make_cdf97_f32(), 3);
for signal in [[1.0; 256], [2.0; 256]] {
    workspace.forward(&signal).unwrap();
    // Remove the finest detail band before reconstruction.
    let (_, details) = workspace.level_mut(0).unwrap();
    details.fill(0.0);
    let reconstructed = workspace.inverse().unwrap();
    assert_eq!(reconstructed.len(), signal.len());
}
```

## Multiresolution analysis

`mra` splits a MODWT or SWT decomposition into one component per scale plus a smooth trend.
The components are aligned with the signal in time. With `BorderMode::Wrap` they add up to it.
`mra_mirrored` also restores the signal, but without a jump where its two ends would meet.

```rust
use osclet::{BorderMode, DaubechiesFamily, Osclet, modwt_border_length};
use std::sync::Arc;

let signal: Vec<f64> = (0..512).map(|i| (i as f64 * 0.3).sin() + 0.01 * i as f64).collect();
let modwt = Osclet::make_modwt_f64(Arc::new(DaubechiesFamily::Db4), BorderMode::Wrap).unwrap();

let mra = modwt.mra_mirrored(&signal, 4).unwrap();
for (j, detail) in mra.details.iter().enumerate() {
    let energy: f64 = detail.iter().map(|v| v * v).sum();
    // Samples this close to either end depend on the border.
    let border = modwt_border_length(j + 1, modwt.filter_length());
    println!("level {}: energy {energy:.3}, border {border}", j + 1);
}
```

## Variance and denoising

`variance` shows which scales hold the variation of a signal. `shrink` removes the
coefficients that are likely noise. Both account for the scaling of MODWT and SWT.
For the bands of a decimated DWT use the free functions `noise_sigma` and `shrink`.

```rust
use osclet::{BorderMode, DaubechiesFamily, Osclet, ThresholdRule, universal_threshold};
use std::sync::Arc;

let signal: Vec<f64> = (0..512)
    .map(|i| (i as f64 * 0.02).sin() + 0.1 * ((i * i) as f64).sin())
    .collect();
let modwt = Osclet::make_modwt_f64(Arc::new(DaubechiesFamily::Db4), BorderMode::Wrap).unwrap();
let mut bands = modwt.multi_dwt(&signal, 5).unwrap();

for (j, level) in modwt.variance(&bands).unwrap().iter().enumerate() {
    println!("level {}: variance {:?}", j + 1, level.unbiased);
}

let sigma = modwt.noise_sigma(&bands).unwrap();
let threshold = universal_threshold(sigma, signal.len());
modwt.shrink(&mut bands, threshold, ThresholdRule::Soft).unwrap();
let denoised = modwt.multi_idwt(&bands).unwrap();
assert_eq!(denoised.len(), signal.len());
```

----

This project is licensed under either of

- BSD-3-Clause License (see [LICENSE](LICENSE.md))
- Apache License, Version 2.0 (see [LICENSE](LICENSE-APACHE.md))

at your option.
