/*
 * Copyright (c) Radzivon Bartoshyk. All rights reserved.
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
use crate::WaveletSample;
use num_traits::AsPrimitive;
use std::fmt::{Display, Formatter};

#[repr(C)]
#[derive(Debug, Copy, Clone, Ord, PartialOrd, Eq, PartialEq, Default)]
/// Declares an edge handling mode
pub enum BorderMode {
    /// If kernel goes out of bounds it will be clipped to an edge and edge pixel replicated across filter
    Clamp,
    /// If filter goes out of bounds image will be replicated with rule `cdefgh|abcdefgh|abcdefg`
    #[default]
    Wrap,
    /// If filter goes out of bounds image will be replicated with rule `fedcba|abcdefgh|hgfedcb`
    Reflect,
    /// If filter goes out of bounds image will be replicated with rule `gfedcb|abcdefgh|gfedcba`
    Reflect101,
    /// If filter goes out of bounds image will be replicated with rule `000000|abcdefgh|000000`
    Zeros,
}

impl Display for BorderMode {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            BorderMode::Clamp => f.write_str("Clamp"),
            BorderMode::Wrap => f.write_str("Wrap"),
            BorderMode::Reflect => f.write_str("Reflect"),
            BorderMode::Reflect101 => f.write_str("Reflect101"),
            BorderMode::Zeros => f.write_str("Zeros"),
        }
    }
}

/// Maps an arbitrary position onto `0..n` according to the border mode.
///
/// In-bounds positions are returned as is; the common single-period overshoot
/// is resolved with plain add/sub, a full periodic reduction is only used when
/// the position lies further than one signal length away.
/// Returns `None` for [`BorderMode::Zeros`] out-of-bounds positions.
#[inline(always)]
pub(crate) fn border_index(mode: BorderMode, p: isize, n: isize) -> Option<usize> {
    if p >= 0 && p < n {
        return Some(p as usize);
    }
    match mode {
        BorderMode::Clamp => Some(if p < 0 { 0 } else { (n - 1) as usize }),
        BorderMode::Wrap => Some(if p < 0 && p >= -n {
            (p + n) as usize
        } else if p >= n && p < 2 * n {
            (p - n) as usize
        } else {
            p.rem_euclid(n) as usize
        }),
        BorderMode::Reflect => {
            // fedcba|abcdefgh|hgfedcb
            if p < 0 && p >= -n {
                Some((-p - 1) as usize)
            } else if p >= n && p < 2 * n {
                Some((2 * n - 1 - p) as usize)
            } else {
                let period = 2 * n;
                let q = p.rem_euclid(period);
                Some(if q < n { q } else { period - 1 - q } as usize)
            }
        }
        BorderMode::Reflect101 => {
            // gfedcb|abcdefgh|gfedcba
            if n == 1 {
                return Some(0);
            }
            if p < 0 && p > -n {
                Some((-p) as usize)
            } else if p >= n && p < 2 * n - 1 {
                Some((2 * n - 2 - p) as usize)
            } else {
                let period = 2 * (n - 1);
                let q = p.rem_euclid(period);
                Some(if q < n { q } else { period - q } as usize)
            }
        }
        BorderMode::Zeros => None,
    }
}

#[allow(dead_code)]
pub(crate) struct BorderInterpolation {
    mode: BorderMode,
    end: isize,
}

#[allow(dead_code)]
impl BorderInterpolation {
    pub(crate) fn new(mode: BorderMode, start: isize, end: isize) -> Self {
        debug_assert_eq!(start, 0);
        Self { mode, end }
    }

    #[inline(always)]
    pub(crate) fn interpolate<T: WaveletSample>(&self, arr: &[T], position: isize) -> T
    where
        f64: AsPrimitive<T>,
    {
        debug_assert!(self.end as usize <= arr.len());
        match border_index(self.mode, position, self.end) {
            Some(idx) => unsafe { *arr.get_unchecked(idx) },
            None => 0f64.as_(),
        }
    }
}
