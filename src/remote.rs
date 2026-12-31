//! A stick somewhere on the network, through `movidius-rust daemon` ([`crate::service`]).
//!
//! [`Remote`] does what [`crate::stick::Stick`] does, one call a request. For many inputs on the same weights open a [`Stream`]: the
//! weights cross the network once and the results come back as they are ready.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use anyhow::{anyhow, bail, ensure, Context, Result};

use crate::service::{floats, Body, RESULT_HEAD};
use crate::stick::{CallInfo, Compute};

/// Inputs [`Stream::each`] keeps under way: one on the stick, one waiting there.
const AHEAD: usize = 2;
/// A first call may have to boot the stick and wait for another stream.
const PATIENCE: Duration = Duration::from_secs(90);

pub struct Remote {
    addr: String,
    pub last: CallInfo,
}

/// One open stream. At most a few results may be left unread: when nobody reads them the service stops and closes after 30 s.
pub struct Stream {
    tx: TcpStream,
    rx: Option<Body<BufReader<TcpStream>>>,
    host: String,
    in_len: usize,
    pub last: CallInfo,
}

fn push(v: &mut Vec<u8>, x: &[f32]) {
    x.iter().for_each(|x| v.extend(x.to_le_bytes()));
}

impl Remote {
    /// `addr` = `host:port`, with or without `http://`. Any daemon will do: one without the stick passes the work on.
    pub fn open(addr: &str) -> Result<Self> {
        let addr = addr.trim_start_matches("http://").trim_end_matches('/').to_string();
        let r = Self { addr, last: CallInfo::default() };
        let t = r.get("/status")?;
        ensure!(t.contains("\"generation\""), "the service at {} answers but reaches no stick: {t}", r.addr);
        Ok(r)
    }

    /// The service named by `MOVIDIUS_URL`, else the one on this machine.
    pub fn find() -> Result<Self> {
        Self::open(&std::env::var("MOVIDIUS_URL").unwrap_or_else(|_| "127.0.0.1:8185".into()))
    }

    fn connect(&self) -> Result<TcpStream> {
        let a = self.addr.to_socket_addrs().with_context(|| self.addr.clone())?.next().ok_or_else(|| anyhow!("{}: no address", self.addr))?;
        let s = TcpStream::connect_timeout(&a, Duration::from_secs(5)).with_context(|| format!("no Movidius service at {}", self.addr))?;
        s.set_read_timeout(Some(PATIENCE))?;
        s.set_write_timeout(Some(PATIENCE))?;
        s.set_nodelay(true)?;
        Ok(s)
    }

    /// The body of a plain GET.
    pub fn get(&self, path: &str) -> Result<String> {
        let mut s = self.connect()?;
        write!(s, "GET {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n", self.addr)?;
        let mut t = String::new();
        s.read_to_string(&mut t)?;
        Ok(t.split_once("\r\n\r\n").map(|x| x.1.to_string()).unwrap_or_default())
    }

    /// `target` with its query; `first` = what goes before the inputs; `in_len` = f32 values of one input.
    fn start(&self, target: &str, first: &[u8], in_len: usize) -> Result<Stream> {
        let mut tx = self.connect()?;
        write!(tx, "POST {target}&out=f32 HTTP/1.1\r\nHost: {}\r\nContent-Type: application/octet-stream\r\nTransfer-Encoding: chunked\r\n\r\n", self.addr)?;
        let mut s = Stream { tx, rx: None, host: self.addr.clone(), in_len, last: CallInfo::default() };
        // a refused request may close while the weights are still going out: its answer says why, so look for that first
        if let Err(e) = s.chunk(first) {
            return Err(s.recv().err().unwrap_or(e));
        }
        Ok(s)
    }

    /// `x[m][k] * w[k][n] + bias[n]` for input after input.
    pub fn matmul_stream(&self, m: usize, k: usize, n: usize, w: &[f32], bias: Option<&[f32]>, relu: bool) -> Result<Stream> {
        ensure!(w.len() == k * n && bias.is_none_or(|b| b.len() == n), "matmul {m} x {k} x {n}: got {} weights", w.len());
        let mut v = Vec::with_capacity(4 * (w.len() + n));
        push(&mut v, w);
        push(&mut v, bias.unwrap_or(&[]));
        self.start(&format!("/v1/matmul?m={m}&k={k}&n={n}&bias={}&relu={}", bias.is_some() as u8, relu as u8), &v, m * k)
    }

    /// [`crate::stick::Stick::conv2d`] for input after input.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_stream(&self, h: usize, wd: usize, c_in: usize, c_out: usize, k: usize, w: &[f32], bias: Option<&[f32]>) -> Result<Stream> {
        ensure!(w.len() == k * k * c_in * c_out && bias.is_none_or(|b| b.len() == c_out), "conv2d: got {} weights", w.len());
        let mut v = Vec::with_capacity(4 * (w.len() + c_out));
        push(&mut v, w);
        push(&mut v, bias.unwrap_or(&[]));
        self.start(&format!("/v1/conv2d?h={h}&w={wd}&cin={c_in}&cout={c_out}&k={k}&bias={}", bias.is_some() as u8), &v, h * wd * c_in)
    }

    /// A compiled graph sent along, for inputs of `in_len` values.
    pub fn graph_stream(&self, blob: &[u8], in_len: usize) -> Result<Stream> {
        self.start(&format!("/v1/stream?graph_bytes={}", blob.len()), blob, in_len)
    }

    fn once(&mut self, mut s: Stream, x: &[f32]) -> Result<Vec<f32>> {
        s.send(x)?;
        s.finish()?;
        let y = s.recv()?.ok_or_else(|| anyhow!("the service returned no result"))?;
        self.last = s.last.clone();
        Ok(y)
    }
}

impl Compute for Remote {
    fn matmul(&mut self, m: usize, k: usize, n: usize, x: &[f32], w: &[f32], bias: Option<&[f32]>, relu: bool) -> Result<Vec<f32>> {
        let s = self.matmul_stream(m, k, n, w, bias, relu)?;
        self.once(s, x)
    }
    fn conv2d(&mut self, h: usize, wd: usize, c_in: usize, c_out: usize, k: usize, x: &[f32], w: &[f32], bias: Option<&[f32]>) -> Result<Vec<f32>> {
        let s = self.conv2d_stream(h, wd, c_in, c_out, k, w, bias)?;
        self.once(s, x)
    }
    fn last(&self) -> CallInfo {
        self.last.clone()
    }
}

impl Stream {
    fn chunk(&mut self, b: &[u8]) -> Result<()> {
        let mut v = format!("{:x}\r\n", b.len()).into_bytes();
        v.extend_from_slice(b);
        v.extend_from_slice(b"\r\n");
        self.tx.write_all(&v).with_context(|| format!("sending to {}", self.host))
    }

    pub fn send(&mut self, x: &[f32]) -> Result<()> {
        ensure!(x.len() == self.in_len, "this stream takes inputs of {} values, got {}", self.in_len, x.len());
        let mut v = Vec::with_capacity(4 * x.len());
        push(&mut v, x);
        if let Err(e) = self.chunk(&v) {
            return Err(self.recv().err().unwrap_or(e));
        }
        Ok(())
    }

    /// No more inputs; results still under way can be read.
    pub fn finish(&mut self) -> Result<()> {
        Ok(self.tx.write_all(b"0\r\n\r\n")?)
    }

    /// The next result in the order the inputs went in; None when the stream is over.
    pub fn recv(&mut self) -> Result<Option<Vec<f32>>> {
        if self.rx.is_none() {
            let mut r = BufReader::with_capacity(64 * 1024, self.tx.try_clone()?);
            let mut line = String::new();
            r.read_line(&mut line).with_context(|| format!("waiting for {}", self.host))?;
            let code = line.split_whitespace().nth(1).unwrap_or("").to_string();
            let (mut len, mut chunked) = (None, false);
            loop {
                let mut l = String::new();
                if r.read_line(&mut l)? == 0 || l.trim().is_empty() {
                    break;
                }
                let l = l.to_ascii_lowercase();
                if let Some(v) = l.strip_prefix("content-length:") {
                    len = v.trim().parse().ok();
                }
                chunked |= l.starts_with("transfer-encoding:") && l.contains("chunked");
            }
            let mut b = Body::new(r, len, chunked);
            if code != "200" {
                let mut t = String::new();
                let _ = b.read_to_string(&mut t);
                bail!("{} refused the work ({code}): {t}", self.host);
            }
            self.rx = Some(b);
        }
        let b = self.rx.as_mut().expect("just made");
        let mut h = [0u8; RESULT_HEAD];
        if b.read(&mut h[..1])? == 0 {
            return Ok(None);
        }
        b.read_exact(&mut h[1..])?;
        let word = |i: usize| [h[i], h[i + 1], h[i + 2], h[i + 3]];
        let mut v = Vec::new();
        let n = u32::from_le_bytes(word(4)) as usize;
        b.take(n as u64).read_to_end(&mut v)?;
        ensure!(v.len() == n, "the answer of {} was cut short", self.host);
        if u32::from_le_bytes(word(0)) != 0 {
            bail!("{}: {}", self.host, String::from_utf8_lossy(&v));
        }
        self.last = CallInfo { device_ms: f32::from_le_bytes(word(8)), wall_ms: f32::from_le_bytes(word(12)) as f64, celsius: f32::from_le_bytes(word(16)), loaded_graph: word(20) != [0; 4] };
        Ok(Some(floats(&v)))
    }

    /// Send every input and hand each result to `f`, keeping the stick busy while results travel. Returns how many there were.
    pub fn each<X: AsRef<[f32]>>(mut self, inputs: impl IntoIterator<Item = X>, mut f: impl FnMut(usize, Vec<f32>, &CallInfo)) -> Result<usize> {
        let (mut sent, mut got) = (0usize, 0usize);
        for x in inputs {
            if sent - got >= AHEAD {
                let y = self.recv()?.ok_or_else(|| anyhow!("the stream ended early"))?;
                f(got, y, &self.last);
                got += 1;
            }
            self.send(x.as_ref())?;
            sent += 1;
        }
        self.finish()?;
        while got < sent {
            let y = self.recv()?.ok_or_else(|| anyhow!("the stream ended early"))?;
            f(got, y, &self.last);
            got += 1;
        }
        Ok(got)
    }
}
