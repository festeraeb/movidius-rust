//! One Movidius stick as something a program can hand work to.
//!
//! `Stick` owns the link, remembers which graph is loaded and does the one thing that must never be forgotten:
//! it resets and re-boots the stick before a different graph goes on (a second graph on top of a loaded one hangs
//! the stick until it is unplugged). The stick is reset when the `Stick` is dropped, so the next program finds it clean.
//!
//! `matmul` and `conv2d` take and return plain f32 in the usual layouts. The stick computes in half precision:
//! a result differs from a 32-bit one in about the third digit.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};

use crate::glint::{pad8, pad_input, unpad_output};
use crate::graph::{self, BufferRef, GraphBuilder, PostOp, BUFFER_INPUT, BUFFER_OUTPUT};
use crate::v1::{f32_to_f16, prepare_link, Graph, InferenceResult, Link, Options};

pub const FIRMWARE_FILE: &str = "MvNCAPI-ma2450.mvcmd";

/// Where the firmware is. In order: `MOVIDIUS_FIRMWARE`, `firmware/` here, beside the program, the user's data
/// folder, the system data folders. The file is Intel's and is never shipped with this program.
pub fn find_firmware() -> Result<PathBuf> {
    let mut tried = Vec::new();
    if let Some(p) = std::env::var_os("MOVIDIUS_FIRMWARE") {
        let p = PathBuf::from(p);
        ensure!(p.is_file(), "MOVIDIUS_FIRMWARE names {}, which is not a file", p.display());
        return Ok(p);
    }
    let mut dirs = vec![PathBuf::from("firmware")];
    if let Some(d) = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.to_path_buf())) {
        dirs.push(d.join("firmware"));
        dirs.push(d);
    }
    if let Some(h) = std::env::var_os("HOME") {
        dirs.push(PathBuf::from(h).join(".local/share/movidius"));
    }
    dirs.push("/usr/local/share/movidius".into());
    dirs.push("/usr/share/movidius".into());
    for d in dirs {
        let p = d.join(FIRMWARE_FILE);
        if p.is_file() {
            return Ok(p);
        }
        tried.push(d.display().to_string());
    }
    bail!("no stick firmware ({FIRMWARE_FILE}) found in {}; set MOVIDIUS_FIRMWARE or see the README", tried.join(", "))
}

/// Time and health of the last call.
#[derive(Debug, Clone, Default)]
pub struct CallInfo {
    /// Time inside the stick's compute cores, as the firmware reports it.
    pub device_ms: f32,
    /// Send, compute and read back.
    pub wall_ms: f64,
    pub celsius: f32,
    /// True when this call had to reset the stick and load a graph first.
    pub loaded_graph: bool,
}

/// Most graphs kept built on the host side.
const KEEP_BUILT: usize = 32;

/// What a program needs of a stick, whether it is in this machine ([`Stick`]) or somewhere on the network
/// ([`crate::remote::Remote`]).
pub trait Compute {
    /// `x[m][k] * w[k][n] + bias[n]`, row-major, optionally followed by ReLU.
    #[allow(clippy::too_many_arguments)]
    fn matmul(&mut self, m: usize, k: usize, n: usize, x: &[f32], w: &[f32], bias: Option<&[f32]>, relu: bool) -> Result<Vec<f32>>;
    /// See [`Stick::conv2d`].
    #[allow(clippy::too_many_arguments)]
    fn conv2d(&mut self, h: usize, wd: usize, c_in: usize, c_out: usize, k: usize, x: &[f32], w: &[f32], bias: Option<&[f32]>) -> Result<Vec<f32>>;
    /// Time and temperature of the last call.
    fn last(&self) -> CallInfo;
}

impl Compute for Stick {
    fn matmul(&mut self, m: usize, k: usize, n: usize, x: &[f32], w: &[f32], bias: Option<&[f32]>, relu: bool) -> Result<Vec<f32>> {
        Stick::matmul(self, m, k, n, x, w, bias, relu)
    }
    fn conv2d(&mut self, h: usize, wd: usize, c_in: usize, c_out: usize, k: usize, x: &[f32], w: &[f32], bias: Option<&[f32]>) -> Result<Vec<f32>> {
        Stick::conv2d(self, h, wd, c_in, c_out, k, x, w, bias)
    }
    fn last(&self) -> CallInfo {
        self.last.clone()
    }
}

/// How [`Stick`] knows a compiled graph again.
pub fn graph_key(blob: &[u8]) -> u64 {
    key(&[blob])
}

pub struct Stick {
    firmware: String,
    shaves: u16,
    graph: Option<(u64, Graph<'static>)>,
    built: HashMap<u64, Arc<Vec<u8>>>,
    pub last: CallInfo,
}

fn key(parts: &[&[u8]]) -> u64 {
    use std::hash::Hasher;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for p in parts {
        h.write_usize(p.len());
        h.write(p);
    }
    h.finish()
}

fn bytes(v: &[f32]) -> &[u8] {
    // f32 has no padding and any bit pattern is a valid u8
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

fn dims(d: &[usize]) -> Vec<u8> {
    d.iter().flat_map(|x| (*x as u64).to_le_bytes()).collect()
}

/// Half precision stops at 65504; a value past that would turn into infinity without a word.
fn check_range(what: &str, v: &[f32]) -> Result<()> {
    if let Some(x) = v.iter().find(|x| !x.is_finite() || x.abs() > 65504.0) {
        bail!("{what} holds {x}, which half precision cannot carry");
    }
    Ok(())
}

impl Stick {
    /// Finds the firmware and checks that it reads; the stick itself is touched on the first call.
    pub fn open() -> Result<Self> {
        Self::with_firmware(&find_firmware()?.to_string_lossy())
    }

    pub fn with_firmware(path: &str) -> Result<Self> {
        crate::mvcmd::parse_mvcmd(path).with_context(|| format!("stick firmware {path}"))?;
        ensure!(!crate::device::scan_devices()?.is_empty(), "no Movidius stick on any USB port");
        Ok(Self { firmware: path.to_string(), shaves: 12, graph: None, built: HashMap::new(), last: CallInfo::default() })
    }

    /// Run a compiled graph file on one input (half-precision bits, `[y][x][c]`). The graph stays loaded, so calling
    /// again with the same file costs only the run.
    pub fn run_graph(&mut self, blob: &[u8], input: &[u16]) -> Result<InferenceResult> {
        self.run_keyed(key(&[blob]), blob, input)
    }

    /// [`Stick::run_graph`] for a graph whose [`graph_key`] is known, so a stream does not hash the file for every frame.
    pub fn run_keyed(&mut self, k: u64, blob: &[u8], input: &[u16]) -> Result<InferenceResult> {
        let load = self.graph.as_ref().is_none_or(|(have, _)| *have != k);
        if load {
            self.unload()?;
            let link = prepare_link(&self.firmware)?;
            self.graph = Some((k, Arc::new(link).allocate_graph_owned(blob, Options::default())?));
        }
        let r = match self.graph.as_mut().expect("just loaded").1.infer(input) {
            Ok(r) => r,
            Err(e) => {
                let _ = self.unload();
                return Err(e);
            }
        };
        if let Some(e) = &r.device_error {
            let e = e.clone();
            let _ = self.unload();
            bail!("the stick refused the graph: {e}");
        }
        self.last = CallInfo {
            device_ms: r.device_total_ms(),
            wall_ms: r.wall.as_secs_f64() * 1e3,
            celsius: r.thermal.first().copied().unwrap_or(f32::NAN),
            loaded_graph: load,
        };
        Ok(r)
    }

    /// One status read, over the loaded graph's link when there is one (only one program may hold the USB interface).
    pub fn with_link<T>(&self, f: impl FnOnce(&Link) -> T) -> Result<T> {
        Ok(match &self.graph {
            Some((_, g)) => f(g.link()),
            None => f(&Link::open()?),
        })
    }

    pub fn has_graph(&self) -> bool {
        self.graph.is_some()
    }

    /// Reset the stick. It comes back unbooted; the next call boots it.
    pub fn unload(&mut self) -> Result<()> {
        if let Some((_, g)) = self.graph.take() {
            g.reset_device()?;
            drop(g);
            std::thread::sleep(Duration::from_millis(1200));
        }
        Ok(())
    }

    fn built(&mut self, k: u64, make: impl FnOnce() -> Result<Vec<u8>>) -> Result<Arc<Vec<u8>>> {
        if let Some(b) = self.built.get(&k) {
            return Ok(Arc::clone(b));
        }
        let b = Arc::new(make()?);
        if self.built.len() >= KEEP_BUILT {
            self.built.clear();
        }
        self.built.insert(k, Arc::clone(&b));
        Ok(b)
    }

    /// `x[m][k] * w[k][n] + bias[n]`, row-major, optionally followed by ReLU.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul(&mut self, m: usize, k: usize, n: usize, x: &[f32], w: &[f32], bias: Option<&[f32]>, relu: bool) -> Result<Vec<f32>> {
        ensure!(m > 0 && k > 0 && n > 0, "matmul {m} x {k} x {n}: a size is zero");
        ensure!(x.len() == m * k && w.len() == k * n, "matmul {m} x {k} x {n}: got {} and {} values", x.len(), w.len());
        ensure!(bias.is_none_or(|b| b.len() == n), "matmul: the bias must have {n} values");
        check_range("the input", x)?;
        check_range("the weights", w)?;
        let shaves = self.shaves;
        let id = key(&[b"matmul", &dims(&[m, k, n, relu as usize, bias.is_some() as usize]), bytes(w), bytes(bias.unwrap_or(&[]))]);
        let blob = self.built(id, || graph::compile_gemm_f32(m as u32, k as u32, n as u32, w, bias, relu, shaves))?;
        let x16: Vec<u16> = x.iter().map(|v| f32_to_f16(*v)).collect();
        let out = self.run_graph(&blob, &x16)?.output_f32();
        ensure!(out.len() == m * n, "the stick returned {} values, expected {}", out.len(), m * n);
        Ok(out)
    }

    /// K x K convolution, stride 1, zero padding of K/2 (same size out). Input `[y][x][c_in]`, weights
    /// `[ky][kx][c_in][c_out]`, output `[y][x][c_out]`. K odd.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d(&mut self, h: usize, wd: usize, c_in: usize, c_out: usize, k: usize, x: &[f32], w: &[f32], bias: Option<&[f32]>) -> Result<Vec<f32>> {
        ensure!(h > 0 && wd > 0 && c_in > 0 && c_out > 0, "conv2d: a size is zero");
        ensure!(k % 2 == 1 && k <= 11, "conv2d: the kernel must be odd and at most 11, got {k}");
        ensure!(x.len() == h * wd * c_in, "conv2d: input has {} values, expected {}", x.len(), h * wd * c_in);
        ensure!(w.len() == k * k * c_in * c_out, "conv2d: weights have {} values, expected {}", w.len(), k * k * c_in * c_out);
        ensure!(bias.is_none_or(|b| b.len() == c_out), "conv2d: the bias must have {c_out} values");
        check_range("the input", x)?;
        check_range("the weights", w)?;
        let shaves = self.shaves;
        let id = key(&[b"conv2d", &dims(&[h, wd, c_in, c_out, k, bias.is_some() as usize]), bytes(w), bytes(bias.unwrap_or(&[]))]);
        let (ci, co) = (pad8(c_in), pad8(c_out));
        let blob = self.built(id, || {
            let mut w16 = vec![0u16; k * k * ci * co];
            for t in 0..k * k {
                for c in 0..c_in {
                    for o in 0..c_out {
                        w16[(t * ci + c) * co + o] = f32_to_f16(w[(t * c_in + c) * c_out + o]);
                    }
                }
            }
            let b16 = bias.map(|b| {
                let mut v = vec![0u16; co];
                v.iter_mut().zip(b).for_each(|(a, b)| *a = f32_to_f16(*b));
                v
            });
            let mut gb = GraphBuilder::new(shaves);
            gb.add_input_data_stage(wd as u32, h as u32, ci as u32);
            gb.add_conv_stage(
                "conv",
                wd as u32,
                h as u32,
                ci as u32,
                co as u32,
                k as u32,
                &w16,
                b16.as_deref(),
                PostOp::Bias,
                BufferRef { offset: 0, index: BUFFER_INPUT },
                BufferRef { offset: 0, index: BUFFER_OUTPUT },
            )?;
            gb.build()
        })?;
        let x16: Vec<u16> = x.iter().map(|v| f32_to_f16(*v)).collect();
        let raw = self.run_graph(&blob, &pad_input(&x16, c_in))?.output_f32();
        ensure!(raw.len() == h * wd * co, "the stick returned {} values, expected {}", raw.len(), h * wd * co);
        Ok(unpad_output(&raw, c_out))
    }
}

impl Drop for Stick {
    fn drop(&mut self) {
        let _ = self.unload();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_half_precision_cannot_carry_are_refused() {
        assert!(check_range("x", &[1.0, 65504.0, -65504.0]).is_ok());
        assert!(check_range("x", &[70000.0]).is_err());
        assert!(check_range("x", &[f32::NAN]).is_err());
    }

    #[test]
    fn a_graph_is_known_by_shape_and_weights() {
        let a = key(&[b"matmul", &dims(&[2, 3, 4]), bytes(&[1.0, 2.0])]);
        assert_eq!(a, key(&[b"matmul", &dims(&[2, 3, 4]), bytes(&[1.0, 2.0])]));
        assert_ne!(a, key(&[b"matmul", &dims(&[3, 2, 4]), bytes(&[1.0, 2.0])]));
        assert_ne!(a, key(&[b"matmul", &dims(&[2, 3, 4]), bytes(&[1.0, 2.5])]));
    }
}
