//! Glint pass: a fixed-weight convolution that turns a 4-band water tile into surface-reflection contrasts.
//!
//! Operator's idea (2026-11-23): on a calm day a belching well should show in sun glint. Water sends
//! almost no light back in the short-wave infrared, so what a satellite sees there over water is light
//! mirrored off the surface: the glint. A patch where the surface is rougher (a boil) or smoother (a film)
//! than the water round it changes the glint by the same amount in every band; a change in water colour
//! (silt, algae) does not reach the short-wave bands.
//!
//! Nothing here is trained. The weights are written out by hand from that reasoning, so the stick (or the
//! CPU reference below) only does arithmetic; judging a result is the caller's job.
//!
//! Input tile, HWC, 4 channels, reflectance x 1000: red (B04), near-infrared (B08), short-wave 1.6 um (B11),
//! short-wave 2.2 um (B12). Output, HWC, 6 channels:
//!   0 glint contrast:   centre minus surround of the mean of the two short-wave bands
//!   1 near-infrared contrast
//!   2 red contrast
//!   3 glint level:      box mean of the two short-wave bands (how much glint the tile has at all)
//!   4 flat contrast:    centre minus surround of the mean of near-infrared and both short-wave bands
//!   5 colour contrast:  centre minus surround of red minus glint (what is left for the water itself)
//! "Centre" is the middle 3 x 3 cells, "surround" the rest of the K x K window. Cells nearer than K/2 to the
//! tile edge see zero padding and must be ignored.

use anyhow::{bail, Result};

use crate::graph::{BufferRef, GraphBuilder, PostOp, BUFFER_INPUT, BUFFER_OUTPUT};
use crate::v1::{f16_to_f32, f32_to_f16};

pub const C_IN: usize = 4;
pub const C_OUT: usize = 6;
pub const OUT_NAMES: [&str; C_OUT] = ["glint_contrast", "nir_contrast", "red_contrast", "glint_level", "flat_contrast", "colour_contrast"];

/// Band mix of each output: weights on (red, nir, sw1, sw2), and whether the spatial part is the box mean.
const MIX: [([f32; C_IN], bool); C_OUT] = [
    ([0.0, 0.0, 0.5, 0.5], false),
    ([0.0, 1.0, 0.0, 0.0], false),
    ([1.0, 0.0, 0.0, 0.0], false),
    ([0.0, 0.0, 0.5, 0.5], true),
    ([0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], false),
    ([1.0, 0.0, -0.5, -0.5], false),
];

/// Weights in the stick's order `[ky][kx][c_in][c_out]`.
pub fn kernels(k: usize) -> Result<Vec<f32>> {
    if k < 5 || k % 2 == 0 || k > 11 {
        bail!("glint kernel must be odd, 5 to 11; got {k}");
    }
    let (mid, n_centre, n_all) = (k / 2, 9.0f32, (k * k) as f32);
    let mut w = vec![0.0f32; k * k * C_IN * C_OUT];
    for ky in 0..k {
        for kx in 0..k {
            let centre = ky.abs_diff(mid) <= 1 && kx.abs_diff(mid) <= 1;
            let cs = if centre { 1.0 / n_centre } else { -1.0 / (n_all - n_centre) };
            for (co, (mix, is_box)) in MIX.iter().enumerate() {
                let spatial = if *is_box { 1.0 / n_all } else { cs };
                for ci in 0..C_IN {
                    w[((ky * k + kx) * C_IN + ci) * C_OUT + co] = spatial * mix[ci];
                }
            }
        }
    }
    Ok(w)
}

/// Deterministic uneven weights of the same shape, to prove the tap order on hardware (a mirrored or
/// transposed layout gives a different answer with these; the real kernels are symmetric and would not).
pub fn selftest_kernels(k: usize) -> Vec<f32> {
    selftest_kernels_shape(k, C_IN, C_OUT)
}

pub fn selftest_kernels_shape(k: usize, c_in: usize, c_out: usize) -> Vec<f32> {
    (0..k * k * c_in * c_out).map(|i| ((((i * 37 + 11) % 53) as f32) - 26.0) * 0.004).collect()
}

pub fn compile(width: u32, height: u32, k: usize, weights: &[f32], shaves: u16) -> Result<Vec<u8>> {
    compile_shape(width, height, k, C_IN, C_OUT, weights, shaves)
}

/// Channel counts the firmware's K x K routines compute correctly: multiples of 8, at least 8.
///
/// Measured on an NCS1 on 2026-12-13 with numbered weights and impulse inputs (tools/convprobe*.py):
/// with 8 or 16 input channels and 8 output channels, K = 3 and K = 5 use every weight exactly as
/// `[ky][kx][c_in][c_out]` and return the result pixel by pixel, `[y][x][channel]`. With 4 or 2 input
/// channels the firmware takes a slower routine that uses ONLY THE LAST input channel and returns
/// `[y][channel][x]`; with 8 in and 6 out it refuses ("3x3 Convolution outputChannels Dimension too small").
/// A 1 x 1 convolution is right for any counts. So K x K graphs are built with both counts padded up.
pub fn pad8(c: usize) -> usize {
    c.div_ceil(8).max(1) * 8
}

/// Input for the padded graph: `c_in` channels per pixel widened to `pad8(c_in)` with zeros.
pub fn pad_input(x16: &[u16], c_in: usize) -> Vec<u16> {
    let cp = pad8(c_in);
    let mut out = vec![0u16; x16.len() / c_in * cp];
    for (p, px) in x16.chunks_exact(c_in).enumerate() {
        out[p * cp..p * cp + c_in].copy_from_slice(px);
    }
    out
}

/// The stick's result (`[y][x][pad8(c_out)]`) cut back to `c_out` channels per pixel.
pub fn unpad_output(raw: &[f32], c_out: usize) -> Vec<f32> {
    let cp = pad8(c_out);
    raw.chunks_exact(cp).flat_map(|px| px[..c_out].iter().copied()).collect()
}

/// The same one-convolution graph for any channel counts. The graph itself has `pad8(c_in)` input and
/// `pad8(c_out)` output channels (extra weights are zero): feed it `pad_input`, read it with `unpad_output`.
pub fn compile_shape(width: u32, height: u32, k: usize, c_in: usize, c_out: usize, weights: &[f32], shaves: u16) -> Result<Vec<u8>> {
    if weights.len() != k * k * c_in * c_out {
        bail!("weights: expected {k}*{k}*{c_in}*{c_out} values, got {}", weights.len());
    }
    let (ci, co) = (pad8(c_in), pad8(c_out));
    let mut w16 = vec![0u16; k * k * ci * co];
    for t in 0..k * k {
        for c in 0..c_in {
            for o in 0..c_out {
                w16[(t * ci + c) * co + o] = f32_to_f16(weights[(t * c_in + c) * c_out + o]);
            }
        }
    }
    let mut gb = GraphBuilder::new(shaves);
    gb.add_input_data_stage(width, height, ci as u32);
    gb.add_conv_stage(
        "glint",
        width,
        height,
        ci as u32,
        co as u32,
        k as u32,
        &w16,
        None,
        PostOp::Bias,
        BufferRef { offset: 0, index: BUFFER_INPUT },
        BufferRef { offset: 0, index: BUFFER_OUTPUT },
    )?;
    gb.build()
}
/// The same convolution on the CPU with the stick's rounding: inputs and weights rounded to FP16, sums in f32.
pub fn cpu_ref(width: usize, height: usize, k: usize, x16: &[u16], weights: &[f32]) -> Vec<f32> {
    cpu_ref_shape(width, height, k, C_IN, C_OUT, x16, weights)
}

pub fn cpu_ref_shape(width: usize, height: usize, k: usize, c_in: usize, c_out: usize, x16: &[u16], weights: &[f32]) -> Vec<f32> {
    let x: Vec<f32> = x16.iter().map(|&h| f16_to_f32(h)).collect();
    let w: Vec<f32> = weights.iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect();
    let pad = (k / 2) as isize;
    let mut out = vec![0.0f32; width * height * c_out];
    for y in 0..height as isize {
        for xx in 0..width as isize {
            let mut acc = vec![0.0f32; c_out];
            for ky in 0..k as isize {
                let iy = y + ky - pad;
                if iy < 0 || iy >= height as isize {
                    continue;
                }
                for kx in 0..k as isize {
                    let ix = xx + kx - pad;
                    if ix < 0 || ix >= width as isize {
                        continue;
                    }
                    let xin = &x[(iy as usize * width + ix as usize) * c_in..][..c_in];
                    let wk = &w[((ky as usize * k + kx as usize) * c_in) * c_out..][..c_in * c_out];
                    for ci in 0..c_in {
                        for co in 0..c_out {
                            acc[co] += xin[ci] * wk[ci * c_out + co];
                        }
                    }
                }
            }
            out[(y as usize * width + xx as usize) * c_out..][..c_out].copy_from_slice(&acc);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn padding_to_eight_channels_round_trips() {
        assert_eq!((pad8(1), pad8(4), pad8(6), pad8(8), pad8(9)), (8, 8, 8, 8, 16));
        let x: Vec<u16> = (0..2 * 3 * 4).map(|i| i as u16 + 1).collect();
        let p = pad_input(&x, 4);
        assert_eq!(p.len(), 2 * 3 * 8);
        assert_eq!(&p[8..12], &x[4..8]);
        assert!(p[12..16].iter().all(|&v| v == 0));
        let raw: Vec<f32> = (0..2 * 8).map(|i| i as f32).collect();
        assert_eq!(unpad_output(&raw, 6), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0]);
    }

    #[test]
    fn contrast_kernels_sum_to_zero_and_box_to_one() {
        let k = 7;
        let w = kernels(k).unwrap();
        for co in 0..C_OUT {
            for ci in 0..C_IN {
                let s: f32 = (0..k * k).map(|t| w[(t * C_IN + ci) * C_OUT + co]).sum();
                let want = if MIX[co].1 { MIX[co].0[ci] } else { 0.0 };
                assert!((s - want).abs() < 1e-5, "out {co} in {ci}: sum {s}, want {want}");
            }
        }
    }

    #[test]
    fn flat_water_gives_no_contrast_and_a_bright_patch_does() {
        let (w, h, k) = (24usize, 24usize, 7usize);
        let mut x = vec![0.0f32; w * h * C_IN];
        for p in 0..w * h {
            x[p * C_IN..][..C_IN].copy_from_slice(&[40.0, 20.0, 10.0, 8.0]);
        }
        // a 3 x 3 patch where every band is 5 higher: a surface change, not a colour change
        for y in 11..14 {
            for xx in 11..14 {
                for c in 0..C_IN {
                    x[(y * w + xx) * C_IN + c] += 5.0;
                }
            }
        }
        let x16: Vec<u16> = x.iter().map(|&v| f32_to_f16(v)).collect();
        let out = cpu_ref(w, h, k, &x16, &kernels(k).unwrap());
        let at = |y: usize, xx: usize, c: usize| out[(y * w + xx) * C_OUT + c];
        assert!(at(5, 5, 0).abs() < 0.02 && at(5, 5, 2).abs() < 0.05, "flat water must give no contrast");
        assert!((at(12, 12, 0) - 5.0).abs() < 0.05, "glint contrast at the patch: {}", at(12, 12, 0));
        assert!((at(12, 12, 4) - 5.0).abs() < 0.05, "flat contrast at the patch: {}", at(12, 12, 4));
        assert!(at(12, 12, 5).abs() < 0.05, "a surface change leaves no colour contrast: {}", at(12, 12, 5));
        assert!((at(5, 5, 3) - 9.0).abs() < 0.02, "glint level is the short-wave mean: {}", at(5, 5, 3));
    }

    #[test]
    fn graph_has_two_stages_and_aligned_weights() {
        let blob = compile(64, 64, 7, &kernels(7).unwrap(), 12).unwrap();
        let dg = crate::graph::dissect_graph(&blob).unwrap();
        assert_eq!(dg.stages.len(), 2);
        assert_eq!(dg.stages[1].radix_x, 7);
        assert_eq!(dg.stages[1].tap_dim_x, 49);
        // the graph carries channel counts padded to eights (see pad8): 4 in -> 8, 6 out -> 8
        assert_eq!(dg.stages[1].dim_z, pad8(C_IN) as u32);
        assert_eq!(dg.stages[1].out_dim_z, pad8(C_OUT) as u32);
        assert_eq!(u32::from_le_bytes(blob[244..248].try_into().unwrap()) % 64, 0);
    }
}
