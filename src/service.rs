//! The stick as a network service: `movidius-rust daemon`.
//!
//! Work is a STREAM: one HTTP request says what to run, its body carries input after input, and each result goes back as soon as the
//! stick has it, on the same connection. One input is simply a stream of one. The daemon keeps the last graph on the stick, so the
//! next stream with the same weights starts at once.
//!
//! The stick can be in any machine. A daemon with no stick of its own passes the connection on to the peer (`--peers`) that has one, so
//! a client may ask any node and nothing changes for it when the stick is moved.
//!
//! The wire format is in `docs/SERVICE.md`; [`crate::remote`] is the Rust client.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex, MutexGuard};
use std::thread::{sleep, spawn};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, ensure, Context, Result};
use tracing::{error, info, warn};

use crate::bootloader::boot_device;
use crate::device::{scan_devices, DeviceState, PID_MYRIAD2_UNBOOTED};
use crate::graph::dissect_graph;
use crate::health;
use crate::own::{self, Own};
use crate::run;
use crate::server::{error_json, f32_json, json_str, node_name, parse_infer_request, query_get};
use crate::stick::{graph_key, CallInfo, Stick};
use crate::v1::GraphInfo;
use shave12::shave_nn::picture::Picture;

/// Seconds between two looks for an unbooted stick.
const WATCH_S: u64 = 5;
/// So long after the last work on Intel's firmware the stick goes back to the home network.
const HOME_AFTER: Duration = Duration::from_secs(60);
/// A stream that sends nothing, or takes no results, for this long is closed and the stick is free again.
const IDLE: Duration = Duration::from_secs(30);
const PEER_TIMEOUT: Duration = Duration::from_secs(2);
/// Marks a request another daemon passed on: it is answered here, never passed on again.
const HOP: &str = "x-movidius-hop";
const MAX_HEAD: usize = 16 * 1024;
/// Largest graph, weight block or input.
const MAX_BLOCK: usize = 64 * 1024 * 1024;
/// Bytes in front of every binary result: u32 code (0 result, 1 error text), u32 payload bytes, f32 stick ms, f32 call ms,
/// f32 degrees C, u32 1 when a graph had to be loaded; little-endian.
pub const RESULT_HEAD: usize = 24;

pub struct Config {
    pub bind: String,
    pub firmware: Option<String>,
    pub auto_boot: bool,
    /// Folder of compiled `.graph` files, and of `.shvn` files for our own firmware, that streams may name.
    pub graphs: PathBuf,
    /// Folder of our own firmware, or `model` ([`crate::own`]).
    pub own_firmware: String,
    /// A network for our own firmware that the stick has whenever nobody wants something else. With it the stick starts with our
    /// firmware, never with Intel's, and comes back to it after work that needed Intel's.
    pub home: Option<String>,
    /// `host:port` of daemons that may have the stick when this one does not.
    pub peers: Vec<String>,
}

/// What the stick runs: Intel's firmware, or our own, never both.
#[derive(Default)]
struct Held {
    intel: Option<Stick>,
    own: Option<Own>,
    /// Last work on Intel's firmware.
    intel_used: Option<Instant>,
}

struct State {
    cfg: Config,
    /// Held by whoever uses the stick, for a whole stream.
    stick: Mutex<Held>,
    boot_error: Mutex<Option<String>>,
}

impl State {
    fn firmware(&self) -> Result<String> {
        Ok(match &self.cfg.firmware {
            Some(f) => f.clone(),
            None => crate::stick::find_firmware()?.to_string_lossy().into_owned(),
        })
    }

    /// The stick, waiting at most `wait` for another stream to end.
    fn take(&self, wait: Duration) -> Option<MutexGuard<'_, Held>> {
        let t = Instant::now();
        loop {
            match self.stick.try_lock() {
                Ok(g) => return Some(g),
                Err(std::sync::TryLockError::Poisoned(p)) => return Some(p.into_inner()),
                Err(_) if t.elapsed() >= wait => return None,
                Err(_) => sleep(Duration::from_millis(5)),
            }
        }
    }
}

pub fn run_service(cfg: Config) -> Result<()> {
    let listener = TcpListener::bind(&cfg.bind).with_context(|| format!("cannot listen on {}", cfg.bind))?;
    info!("Movidius service on http://{}, graphs in {}, peers {:?}", cfg.bind, cfg.graphs.display(), cfg.peers);
    let state = Arc::new(State { cfg, stick: Mutex::default(), boot_error: Mutex::new(None) });
    if state.cfg.auto_boot {
        let st = Arc::clone(&state);
        spawn(move || watchdog(&st));
    }
    let st = Arc::clone(&state);
    spawn(move || keep_awake(&st));
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let st = Arc::clone(&state);
                spawn(move || {
                    if let Err(e) = client(s, &st) {
                        warn!("client: {e:#}");
                    }
                });
            }
            Err(e) => error!("accept: {e}"),
        }
    }
    Ok(())
}

/// Our own firmware resets the stick when nobody asks it anything for some seconds: here somebody does.
fn keep_awake(st: &State) {
    loop {
        sleep(Duration::from_secs(WATCH_S));
        // a stream does that by itself, see `next_picture`
        let Some(mut g) = st.take(Duration::ZERO) else { continue };
        if g.own.as_mut().is_some_and(|o| !o.awake()) {
            warn!("the stick no longer answers with our own firmware; the next request boots it again");
            g.own = None;
        }
    }
}

/// Puts the home network on the stick when one is plugged in, nobody uses it, it has none of our networks, and Intel's firmware
/// has not been asked for anything for a while. True when it was loaded.
fn go_home(st: &State, home: &str, plugged: bool) -> Result<bool> {
    let Some(mut g) = st.take(Duration::ZERO) else { return Ok(false) };
    if !plugged || g.own.is_some() || g.intel_used.is_some_and(|t| t.elapsed() < HOME_AFTER) {
        return Ok(false);
    }
    let file = std::fs::read(st.cfg.graphs.join(format!("{home}{}", own::ENDING))).with_context(|| format!("no {home}{} in the graph folder", own::ENDING))?;
    let new = Own::load(&st.cfg.own_firmware, &file, graph_key(&file), || (g.intel, g.own) = (None, None))?;
    (g.own, g.intel_used) = (Some(new), None);
    Ok(true)
}

/// Boots a stick that shows up unbooted. A fault is said once and retried less and less often, up to every 5 minutes.
fn watchdog(st: &State) {
    let mut last: Option<String> = None;
    let mut wait = WATCH_S;
    loop {
        sleep(Duration::from_secs(wait));
        // what a killed program, or this service before a restart, left on the stick would stay: every look keeps it awake
        if st.take(Duration::ZERO).is_some_and(|g| g.own.is_none() && !own::reset_left_behind()) {
            wait = (wait * 2).min(300);
            continue;
        }
        if let Some(home) = &st.cfg.home {
            let e = match go_home(st, home, !scan_devices().unwrap_or_default().is_empty()) {
                Ok(_) => {
                    (last, wait) = (None, WATCH_S);
                    None
                }
                Err(e) => {
                    let e = format!("home network {home}: {e:#}");
                    if last.as_deref() != Some(e.as_str()) {
                        warn!("{e}");
                    }
                    (last, wait) = (Some(e.clone()), (wait * 2).min(300));
                    Some(e)
                }
            };
            *st.boot_error.lock().unwrap_or_else(|e| e.into_inner()) = e;
            continue;
        }
        let unbooted = || scan_devices().unwrap_or_default().iter().any(|d| d.pid == PID_MYRIAD2_UNBOOTED);
        if !unbooted() {
            (last, wait) = (None, WATCH_S);
            *st.boot_error.lock().unwrap_or_else(|e| e.into_inner()) = None;
            continue;
        }
        // a stream that is changing graphs resets and boots the stick itself
        let Some(_g) = st.take(Duration::ZERO) else { continue };
        if !unbooted() {
            continue;
        }
        let e = match st.firmware().and_then(|f| boot_device(&f)) {
            Ok(r) => {
                info!("booted the stick in {:.2?}", r.total_boot_duration);
                (last, wait) = (None, WATCH_S);
                None
            }
            Err(e) => {
                let e = format!("{e:#}");
                if last.as_deref() != Some(e.as_str()) {
                    warn!("boot failed: {e} (no access? install packaging/99-movidius.rules)");
                }
                (last, wait) = (Some(e.clone()), (wait * 2).min(300));
                Some(e)
            }
        };
        *st.boot_error.lock().unwrap_or_else(|e| e.into_inner()) = e;
    }
}

// ---------------------------------------------------------------- HTTP

/// A request head, kept as it came so that it can be passed on.
struct Head {
    raw: Vec<u8>,
    method: String,
    path: String,
    query: String,
    content_type: String,
    length: Option<usize>,
    chunked: bool,
    expects_continue: bool,
    hop: bool,
}

fn read_head(r: &mut impl BufRead) -> Result<Option<Head>> {
    let mut raw = Vec::new();
    loop {
        let before = raw.len();
        let n = r.by_ref().take((MAX_HEAD - raw.len()) as u64).read_until(b'\n', &mut raw)?;
        if n == 0 {
            if raw.is_empty() {
                return Ok(None);
            }
            bail!("the request head is cut short or longer than {MAX_HEAD} bytes");
        }
        if matches!(&raw[before..], b"\r\n" | b"\n") {
            break;
        }
    }
    let text = String::from_utf8_lossy(&raw).into_owned();
    let mut lines = text.lines();
    let mut first = lines.next().unwrap_or("").split_whitespace();
    let method = first.next().unwrap_or("").to_string();
    let target = first.next().unwrap_or("/").to_string();
    let (path, query) = target.split_once('?').unwrap_or((&target, ""));
    let mut h = Head {
        method,
        path: path.to_string(),
        query: query.to_string(),
        content_type: String::new(),
        length: None,
        chunked: false,
        expects_continue: false,
        hop: false,
        raw: Vec::new(),
    };
    for l in lines {
        let Some((k, v)) = l.split_once(':') else { continue };
        let (k, v) = (k.trim().to_ascii_lowercase(), v.trim());
        match k.as_str() {
            "content-length" => h.length = Some(v.parse().context("Content-Length")?),
            "content-type" => h.content_type = v.to_ascii_lowercase(),
            "transfer-encoding" => h.chunked = v.to_ascii_lowercase().contains("chunked"),
            "expect" => h.expects_continue = v.eq_ignore_ascii_case("100-continue"),
            HOP => h.hop = true,
            _ => {}
        }
    }
    h.raw = raw;
    Ok(Some(h))
}

/// A request body, with or without chunked encoding.
pub(crate) struct Body<R> {
    r: R,
    /// Bytes left in the current chunk, or in the whole body.
    left: usize,
    chunked: bool,
    first: bool,
    done: bool,
}

impl<R: BufRead> Body<R> {
    pub(crate) fn new(r: R, length: Option<usize>, chunked: bool) -> Self {
        let left = if chunked { 0 } else { length.unwrap_or(0) };
        Self { r, left, chunked, first: true, done: !chunked && left == 0 }
    }
}

impl<R: BufRead> Read for Body<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
        if self.done || buf.is_empty() {
            return Ok(0);
        }
        if self.left == 0 {
            // only a chunked body gets here: the next chunk's size line
            let mut line = String::new();
            if !self.first {
                self.r.by_ref().take(2).read_line(&mut line)?;
                line.clear();
            }
            self.first = false;
            self.r.by_ref().take(64).read_line(&mut line)?;
            let size = line.trim().split(';').next().unwrap_or("");
            self.left = usize::from_str_radix(size, 16).map_err(|_| bad("bad chunk size"))?;
            if self.left == 0 {
                self.done = true;
                return Ok(0);
            }
        }
        let n = buf.len().min(self.left);
        let n = self.r.read(&mut buf[..n])?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        self.left -= n;
        if self.left == 0 && !self.chunked {
            self.done = true;
        }
        Ok(n)
    }
}

/// Exactly `n` bytes, or None when the body ends right before them.
fn block(b: &mut impl Read, n: usize) -> Result<Option<Vec<u8>>> {
    ensure!(n <= MAX_BLOCK, "a block of {n} bytes is over the {MAX_BLOCK} byte limit");
    let mut v = Vec::new();
    let got = b.by_ref().take(n as u64).read_to_end(&mut v)?;
    if got == 0 && n > 0 {
        return Ok(None);
    }
    ensure!(got == n, "the body ended {got} bytes into a block of {n}");
    Ok(Some(v))
}

pub(crate) fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn reply(s: &mut TcpStream, code: u16, body: &str) -> Result<()> {
    let reason = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Service Unavailable",
    };
    write!(s, "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())?;
    Ok(s.flush()?)
}

fn client(mut s: TcpStream, st: &State) -> Result<()> {
    s.set_read_timeout(Some(IDLE))?;
    s.set_write_timeout(Some(IDLE))?;
    s.set_nodelay(true)?;
    let mut r = BufReader::with_capacity(64 * 1024, s.try_clone()?);
    let Some(h) = read_head(&mut r)? else { return Ok(()) };
    if !h.hop && scan_devices().unwrap_or_default().is_empty() {
        if let Some(p) = st.cfg.peers.iter().find(|p| peer_has_stick(p)) {
            return pass_on(p, &h, r, s);
        }
    }
    if h.expects_continue {
        s.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }
    match (h.method.as_str(), h.path.as_str()) {
        ("POST" | "PUT", "/v1/stream" | "/v1/infer" | "/v1/matmul" | "/v1/conv2d") => {
            let mut body = Body::new(r, h.length, h.chunked);
            let mut out = Out { s, started: false, binary: query_get(&h.query, "out") == Some("f32") };
            if let Err(e) = stream(st, &h, &mut body, &mut out) {
                out.fail(&e)?;
            }
            out.end()
        }
        _ => {
            let (code, body) = simple(st, &h);
            reply(&mut s, code, &body)
        }
    }
}

// ---------------------------------------------------------------- peers

fn connect(addr: &str) -> Result<TcpStream> {
    let a = addr.to_socket_addrs().with_context(|| format!("peer {addr}"))?.next().ok_or_else(|| anyhow!("peer {addr}: no address"))?;
    Ok(TcpStream::connect_timeout(&a, PEER_TIMEOUT)?)
}

fn peer_has_stick(addr: &str) -> bool {
    let ask = || -> Result<String> {
        let mut s = connect(addr)?;
        s.set_read_timeout(Some(PEER_TIMEOUT))?;
        write!(s, "GET /status HTTP/1.1\r\nHost: {addr}\r\n{HOP}: 1\r\nConnection: close\r\n\r\n")?;
        let mut t = String::new();
        s.take(64 * 1024).read_to_string(&mut t)?;
        Ok(t)
    };
    ask().is_ok_and(|t| t.contains("\"generation\""))
}

/// Hand the connection to `addr`: everything read so far, then both directions until one side is done.
fn pass_on(addr: &str, h: &Head, mut r: BufReader<TcpStream>, client: TcpStream) -> Result<()> {
    let mut up = connect(addr)?;
    up.set_nodelay(true)?;
    let first = h.raw.iter().position(|&b| b == b'\n').map_or(h.raw.len(), |i| i + 1);
    up.write_all(&h.raw[..first])?;
    write!(up, "{HOP}: 1\r\n")?;
    up.write_all(&h.raw[first..])?;
    let mut down = up.try_clone()?;
    let mut to_client = client.try_clone()?;
    let back = spawn(move || {
        let _ = std::io::copy(&mut down, &mut to_client);
        // the answer is complete: wake the other direction, which may be waiting for input that will never come
        let _ = to_client.shutdown(Shutdown::Both);
    });
    let _ = std::io::copy(&mut r, &mut up);
    let _ = up.shutdown(Shutdown::Write);
    let _ = back.join();
    Ok(())
}

// ---------------------------------------------------------------- status

fn simple(st: &State, h: &Head) -> (u16, String) {
    match (h.method.as_str(), h.path.as_str()) {
        ("GET", "/health") => health_json(st),
        ("GET", "/status") => {
            let list: Vec<String> = scan_devices()
                .unwrap_or_default()
                .iter()
                .map(|d| {
                    format!(
                        "{{\"generation\":{},\"vid\":\"0x{:04x}\",\"pid\":\"0x{:04x}\",\"state\":\"{:?}\",\"bus\":{},\"port\":{}}}",
                        json_str(d.chip_generation),
                        d.vid,
                        d.pid,
                        d.state,
                        d.bus_number,
                        json_str(&d.port_path)
                    )
                })
                .collect();
            (200, format!("{{\"devices\":[{}],\"node\":{}}}", list.join(","), json_str(&node_name())))
        }
        ("GET", "/v1/status") => v1_status(st),
        ("GET", "/v1/models") => {
            let l: Vec<String> = networks(st)
                .iter()
                .map(|(n, own)| format!("{{\"id\":{},\"object\":\"model\",\"type\":\"vision_graph\",\"generates_text\":false,\"firmware\":\"{}\"}}", json_str(n), if *own { "own" } else { "intel" }))
                .collect();
            (200, format!("{{\"object\":\"list\",\"data\":[{}]}}", l.join(",")))
        }
        ("GET" | "POST", "/ping") => {
            let count = query_get(&h.query, "count").and_then(|v| v.parse::<usize>().ok()).unwrap_or(20).clamp(1, 1000);
            let Some(g) = st.take(IDLE) else { return (503, error_json("busy", "another stream holds the stick")) };
            match with_link(&g, |l| health::ping(l, count)) {
                Ok(s) => (
                    if s.valid > 0 { 200 } else { 503 },
                    format!(
                        "{{\"protocol\":\"ncsdk-v1 status read\",\"sent\":{},\"valid\":{},\"invalid\":{},\"rtt_us\":{{\"min\":{:.0},\"p50\":{:.0},\"avg\":{:.0},\"max\":{:.0}}},\"myriad_state\":{},\"last_error\":{}}}",
                        s.sent,
                        s.valid,
                        s.invalid,
                        s.min_us,
                        s.p50_us,
                        s.avg_us,
                        s.max_us,
                        json_str(&s.last_state.map_or("none".into(), |x| x.name())),
                        s.last_error.as_deref().map_or("null".into(), json_str)
                    ),
                ),
                Err(e) => (503, error_json("device_error", &format!("{e:#}"))),
            }
        }
        ("POST", "/boot") => {
            let Some(mut g) = st.take(IDLE) else { return (503, error_json("busy", "another stream holds the stick")) };
            // back to the boot ROM first
            g.own = None;
            if let Some(d) = scan_devices().unwrap_or_default().into_iter().find(|d| d.state == DeviceState::Booted) {
                return (200, format!("{{\"status\":\"ok\",\"already_booted\":true,\"booted_pid\":\"0x{:04x}\"}}", d.pid));
            }
            match st.firmware().and_then(|f| boot_device(&f)) {
                Ok(r) => (200, format!("{{\"status\":\"ok\",\"booted_pid\":\"0x{:04x}\",\"total_ms\":{:.2}}}", r.re_enumerated_pid, r.total_boot_duration.as_secs_f64() * 1e3)),
                Err(e) => (503, error_json("boot_failed", &format!("{e:#}"))),
            }
        }
        _ => (404, error_json("not_found", "no such endpoint; see docs/SERVICE.md")),
    }
}

fn with_link<T>(g: &Held, f: impl FnOnce(&crate::v1::Link) -> T) -> Result<T> {
    ensure!(g.own.is_none(), "the stick runs our own firmware, which does not speak Intel's protocol");
    match &g.intel {
        Some(s) => s.with_link(f),
        None => Ok(f(&crate::v1::Link::open()?)),
    }
}

fn v1_status(st: &State) -> (u16, String) {
    let Some(g) = st.take(Duration::ZERO) else {
        return (200, "{\"status\":\"busy\",\"detail\":\"a stream holds the stick\"}".into());
    };
    if let Some(o) = &g.own {
        return (200, format!("{{\"status\":\"ok\",\"protocol\":\"own_firmware\",\"graph_loaded\":true,\"model\":{}}}", o.model()));
    }
    match with_link(&g, health::check).and_then(|r| r) {
        Ok(h) => (
            200,
            format!(
                "{{\"status\":\"ok\",\"protocol\":\"ncsdk-v1\",\"myriad_state\":{},\"status_read_us\":{:.0},\"graph_loaded\":{}}}",
                json_str(&h.state.name()),
                h.status_read_us,
                g.intel.as_ref().is_some_and(Stick::has_graph)
            ),
        ),
        Err(e) => (503, format!("{{\"status\":\"error\",\"error\":{}}}", json_str(&format!("{e:#}")))),
    }
}

fn health_json(st: &State) -> (u16, String) {
    let node = json_str(&node_name());
    let devices = scan_devices().unwrap_or_default();
    if let Some(d) = devices.iter().find(|d| d.state == DeviceState::Booted) {
        let (c, v1) = v1_status(st);
        let status = if v1.contains("\"busy\"") { "busy" } else if c == 200 { "healthy" } else { "degraded" };
        let v = format!("{{\"status\":\"{status}\",\"node\":{node},\"device\":{},\"usb\":\"booted\",\"pid\":\"0x{:04x}\",\"v1\":{v1}}}", json_str(d.chip_generation), d.pid);
        return (c, v);
    }
    if let Some(d) = devices.iter().find(|d| d.state == DeviceState::Own) {
        let (code, status) = match st.take(Duration::ZERO) {
            None => (200, "busy"),
            Some(g) if g.own.as_ref().is_some_and(|o| !o.model()) => (200, "healthy"),
            // another program works with it, or left it behind: then the watchdog resets it, and if it stays like this it hangs
            Some(_) => (503, "not_ours"),
        };
        return (code, format!("{{\"status\":\"{status}\",\"node\":{node},\"device\":{},\"usb\":\"own_firmware\",\"pid\":\"0x{:04x}\"}}", json_str(d.chip_generation), d.pid));
    }
    if let Some(d) = devices.iter().find(|d| d.state == DeviceState::Unbooted) {
        // "standby" only while nothing is wrong; a stick that cannot be booted is a fault
        let why = st.boot_error.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let (code, status) = if why.is_some() { (503, "boot_failed") } else { (200, "standby") };
        let e = why.map_or("null".into(), |w| json_str(&w));
        return (code, format!("{{\"status\":\"{status}\",\"node\":{node},\"device\":{},\"usb\":\"unbooted\",\"pid\":\"0x{:04x}\",\"error\":{e}}}", json_str(d.chip_generation), d.pid));
    }
    let peers = st.cfg.peers.iter().map(|p| json_str(p)).collect::<Vec<_>>().join(",");
    (503, format!("{{\"status\":\"not_found\",\"node\":{node},\"error\":\"no stick here, and no peer that answers has one\",\"peers\":[{peers}]}}"))
}

// ---------------------------------------------------------------- streams

/// The networks in the folder by name, and whether each is for our own firmware. Of two with one name Intel's comes first, or
/// ours on a stick that has a home network; the other can be asked for with its ending.
fn networks(st: &State) -> Vec<(String, bool)> {
    let mut v: Vec<(String, bool)> = std::fs::read_dir(&st.cfg.graphs)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|f| {
            let n = f.file_name();
            let n = n.to_str()?;
            n.strip_suffix(".graph").map(|n| (n.to_string(), false)).or_else(|| n.strip_suffix(own::ENDING).map(|n| (n.to_string(), true)))
        })
        .collect();
    v.sort_by_key(|n| (n.0.clone(), n.1 != st.cfg.home.is_some()));
    v
}

/// What a stream runs on every input.
enum Job {
    Graph { blob: Vec<u8>, key: u64, shape: (u32, u32, u32) },
    Matmul { m: usize, k: usize, n: usize, w: Vec<f32>, bias: Option<Vec<f32>>, relu: bool },
    Conv { h: usize, wd: usize, ci: usize, co: usize, k: usize, w: Vec<f32>, bias: Option<Vec<f32>> },
    /// A network on our own firmware.
    Own { file: Vec<u8>, key: u64 },
}

fn size(q: &str, key: &str) -> Result<usize> {
    let v = query_get(q, key).ok_or_else(|| anyhow!("'{key}' is missing"))?;
    let n: usize = v.parse().map_err(|_| anyhow!("'{key}' must be a whole number"))?;
    ensure!((1..=65536).contains(&n), "'{key}' must be between 1 and 65536");
    Ok(n)
}

/// Product of sizes as a float count that fits a block.
fn count(d: &[usize]) -> Result<usize> {
    let n = d.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).filter(|n| n * 4 <= MAX_BLOCK);
    n.ok_or_else(|| anyhow!("{d:?} values are over the {} MB limit", MAX_BLOCK >> 20))
}

fn read_floats(b: &mut impl Read, n: usize, what: &str) -> Result<Vec<f32>> {
    Ok(floats(&block(b, 4 * n)?.ok_or_else(|| anyhow!("the body ended before {what}"))?))
}

impl Job {
    /// From the query, and for weights or an inline graph from the first bytes of the body.
    fn read(st: &State, h: &Head, b: &mut impl Read) -> Result<Self> {
        let q = h.query.as_str();
        let yes = |k: &str| query_get(q, k) == Some("1");
        match h.path.as_str() {
            "/v1/matmul" => {
                let (m, k, n) = (size(q, "m")?, size(q, "k")?, size(q, "n")?);
                count(&[m, k])?;
                let w = read_floats(b, count(&[k, n])?, "the weights")?;
                let bias = yes("bias").then(|| read_floats(b, n, "the bias")).transpose()?;
                Ok(Job::Matmul { m, k, n, w, bias, relu: yes("relu") })
            }
            "/v1/conv2d" => {
                let (h, wd, ci, co, k) = (size(q, "h")?, size(q, "w")?, size(q, "cin")?, size(q, "cout")?, size(q, "k")?);
                count(&[h, wd, ci])?;
                let w = read_floats(b, count(&[k, k, ci, co])?, "the weights")?;
                let bias = yes("bias").then(|| read_floats(b, co, "the bias")).transpose()?;
                Ok(Job::Conv { h, wd, ci, co, k, w, bias })
            }
            _ => {
                let blob = match (query_get(q, "graph"), query_get(q, "graph_bytes")) {
                    (Some(name), None) => {
                        // only names the folder listing shows: no path reaches the file system
                        let have = networks(st);
                        let same = |n: &&(String, bool)| n.0 == name || name.strip_suffix(if n.1 { own::ENDING } else { ".graph" }) == Some(&n.0);
                        let Some((name, own)) = have.iter().find(same) else {
                            bail!("no graph '{name}' here; there are: {}", have.iter().map(|n| n.0.as_str()).collect::<Vec<_>>().join(", "));
                        };
                        let file = std::fs::read(st.cfg.graphs.join(format!("{name}{}", if *own { own::ENDING } else { ".graph" })))?;
                        if *own {
                            return Ok(Job::Own { key: graph_key(&file), file });
                        }
                        file
                    }
                    (None, Some(n)) => block(b, n.parse().map_err(|_| anyhow!("'graph_bytes' must be a whole number"))?)?.ok_or_else(|| anyhow!("the body ended before the graph"))?,
                    _ => bail!("say graph=NAME, or graph_bytes=N with the compiled graph first in the body"),
                };
                let info = dissect_graph(&blob).context("not a compiled v1 graph")?;
                GraphInfo::parse(&blob).context("the stick would refuse this graph")?;
                let s = info.stages.first().ok_or_else(|| anyhow!("the graph has no stages"))?;
                Ok(Job::Graph { key: graph_key(&blob), shape: (s.dim_x, s.dim_y, s.dim_z), blob })
            }
        }
    }

    /// Bytes of the next input, or None at the end of the body.
    fn input(&self, h: &Head, b: &mut impl Read) -> Result<Option<Vec<u8>>> {
        let n = match self {
            Job::Matmul { m, k, .. } => 4 * m * k,
            Job::Conv { h, wd, ci, .. } => 4 * h * wd * ci,
            Job::Own { .. } => bail!("this network takes pictures"),
            Job::Graph { shape, .. } => {
                if h.path == "/v1/infer" {
                    let mut v = Vec::new();
                    b.take(MAX_BLOCK as u64 + 1).read_to_end(&mut v)?;
                    ensure!(v.len() <= MAX_BLOCK, "the input is over the {} MB limit", MAX_BLOCK >> 20);
                    return Ok((!v.is_empty()).then_some(v));
                }
                let n = count(&[shape.0 as usize, shape.1 as usize, shape.2 as usize])?;
                match query_get(&h.query, "format").unwrap_or("f32") {
                    "f32" => 4 * n,
                    "f16" => 2 * n,
                    "image" => match block(b, 4)? {
                        None => return Ok(None),
                        Some(l) => {
                            let l = u32::from_le_bytes([l[0], l[1], l[2], l[3]]) as usize;
                            return Ok(Some(block(b, l)?.ok_or_else(|| anyhow!("the body ended before an image"))?));
                        }
                    },
                    f => bail!("unknown format '{f}' (f32, f16 or image)"),
                }
            }
        };
        block(b, n)
    }
}

/// The answer side of a stream: one chunk a result, as a line of JSON or as [`RESULT_HEAD`] plus f32 values.
struct Out {
    s: TcpStream,
    started: bool,
    binary: bool,
}

impl Out {
    fn chunk(&mut self, b: &[u8]) -> Result<()> {
        if !self.started {
            let ty = if self.binary { "application/octet-stream" } else { "application/x-ndjson" };
            write!(self.s, "HTTP/1.1 200 OK\r\nContent-Type: {ty}\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")?;
            self.started = true;
        }
        let mut v = format!("{:x}\r\n", b.len()).into_bytes();
        v.extend_from_slice(b);
        v.extend_from_slice(b"\r\n");
        self.s.write_all(&v)?;
        Ok(())
    }

    fn result(&mut self, i: usize, y: &[f32], info: &CallInfo, top: Option<usize>, full: bool) -> Result<()> {
        if self.binary {
            let mut v = Vec::with_capacity(RESULT_HEAD + 4 * y.len());
            v.extend(0u32.to_le_bytes());
            v.extend((4 * y.len() as u32).to_le_bytes());
            v.extend(info.device_ms.to_le_bytes());
            v.extend((info.wall_ms as f32).to_le_bytes());
            v.extend(info.celsius.to_le_bytes());
            v.extend((info.loaded_graph as u32).to_le_bytes());
            y.iter().for_each(|x| v.extend(x.to_le_bytes()));
            return self.chunk(&v);
        }
        let mut l = format!(
            "{{\"input\":{i},\"values\":{},\"stick_ms\":{},\"call_ms\":{:.3},\"celsius\":{},\"loaded_graph\":{}",
            y.len(),
            f32_json(info.device_ms),
            info.wall_ms,
            f32_json(info.celsius),
            info.loaded_graph
        );
        if let Some(k) = top {
            let t: Vec<String> = run::top_k(y, k).into_iter().map(|(c, v)| format!("{{\"class\":{c},\"value\":{}}}", f32_json(v))).collect();
            l.push_str(&format!(",\"top\":[{}]", t.join(",")));
        }
        if full {
            l.push_str(&format!(",\"output\":[{}]", y.iter().map(|v| f32_json(*v)).collect::<Vec<_>>().join(",")));
        }
        l.push_str("}\n");
        self.chunk(l.as_bytes())
    }

    /// Say why the stream stops: as an HTTP status while nothing was sent, else as its last chunk.
    fn fail(&mut self, e: &anyhow::Error) -> Result<()> {
        let text = format!("{e:#}");
        if !self.started && !text.starts_with("stick: ") {
            return reply(&mut self.s, 400, &error_json("invalid_request", &text));
        }
        if !self.started {
            return reply(&mut self.s, 503, &error_json("device_error", &text));
        }
        if self.binary {
            let mut v = vec![0u8; RESULT_HEAD];
            v[..4].copy_from_slice(&1u32.to_le_bytes());
            v[4..8].copy_from_slice(&(text.len() as u32).to_le_bytes());
            v.extend_from_slice(text.as_bytes());
            return self.chunk(&v);
        }
        self.chunk(format!("{}\n", error_json("stream_stopped", &text)).as_bytes())
    }

    fn end(&mut self) -> Result<()> {
        if self.started {
            self.s.write_all(b"0\r\n\r\n")?;
        }
        self.s.flush()?;
        // let the client read the answer before a reset can overtake it when it is still sending
        let _ = self.s.shutdown(Shutdown::Write);
        let _ = self.s.set_read_timeout(Some(Duration::from_millis(500)));
        let _ = std::io::copy(&mut (&self.s).take(1 << 20), &mut std::io::sink());
        Ok(())
    }
}

/// The next picture for a network on our own firmware: the whole body, or pictures with their length in front, or PPM
/// files one after the other.
fn picture(h: &Head, b: &mut impl Read) -> Result<Option<Picture>> {
    let format = query_get(&h.query, "format").unwrap_or(if h.content_type.contains("portable-pixmap") { "ppm" } else { "image" });
    let file = match format {
        "ppm" => {
            let mut b = b.take(MAX_BLOCK as u64);
            let p = Picture::read(&mut b);
            return p.map_err(|e| if b.limit() == 0 { anyhow!("the picture is over the {} MB limit", MAX_BLOCK >> 20) } else { anyhow!(e) });
        }
        "image" if h.path == "/v1/infer" => {
            let mut v = Vec::new();
            b.take(MAX_BLOCK as u64 + 1).read_to_end(&mut v)?;
            ensure!(v.len() <= MAX_BLOCK, "the picture is over the {} MB limit", MAX_BLOCK >> 20);
            (!v.is_empty()).then_some(v)
        }
        "image" => match block(b, 4)? {
            None => None,
            Some(l) => Some(block(b, u32::from_le_bytes([l[0], l[1], l[2], l[3]]) as usize)?.ok_or_else(|| anyhow!("the body ended before a picture"))?),
        },
        f => bail!("unknown format '{f}': a network on our own firmware takes image or ppm"),
    };
    file.map(|f| own::decode(&f)).transpose()
}

/// The next picture, however long the client takes with it: meanwhile the stick hears from us, or it would reset itself. One that
/// is gone all the same is booted again for that picture.
fn next_picture(h: &Head, b: &mut (impl Read + Send), held: &mut Held) -> Result<Option<Picture>> {
    let (give, take) = mpsc::channel();
    std::thread::scope(|s| {
        s.spawn(move || give.send(picture(h, b)));
        loop {
            match take.recv_timeout(Duration::from_secs(2)) {
                Ok(p) => return p,
                Err(mpsc::RecvTimeoutError::Timeout) if held.own.as_mut().is_some_and(|o| !o.awake()) => held.own = None,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(e) => return Err(e.into()),
            }
        }
    })
}

/// A stream for a network on our own firmware.
fn see(st: &State, h: &Head, b: &mut (impl Read + Send), out: &mut Out, (file, key): (&[u8], u64), wait: u64) -> Result<()> {
    ensure!(!out.binary, "a network on our own firmware answers with names and boxes; leave out=f32 away");
    let Some(mut next) = picture(h, b)? else { bail!("the body holds no picture") };
    let Some(mut g) = st.take(Duration::from_secs(wait)) else { bail!("stick: busy with another stream for {wait} s") };
    let on_stick = |e: anyhow::Error| anyhow!("stick: {e:#}");
    let mut i = 0usize;
    loop {
        let load = !g.own.as_ref().is_some_and(|o| o.has(key));
        if load {
            let new = Own::load(&st.cfg.own_firmware, file, key, || (g.intel, g.own) = (None, None)).map_err(on_stick)?;
            g.own = Some(new);
        }
        let own = g.own.as_mut().expect("just loaded");
        let model = if own.model() { ",\"model\":true" } else { "" };
        let (found, ms) = match own.see(&next) {
            Ok(r) => r,
            Err(e) => {
                g.own = None;
                return Err(on_stick(e));
            }
        };
        out.chunk(format!("{{\"input\":{i},\"call_ms\":{ms:.3},\"loaded_graph\":{load}{model},\"found\":{found}}}\n").as_bytes())?;
        i += 1;
        match next_picture(h, b, &mut g)? {
            Some(p) => next = p,
            None => return Ok(()),
        }
    }
}

fn stream(st: &State, h: &Head, b: &mut (impl Read + Send), out: &mut Out) -> Result<()> {
    let job = Job::read(st, h, b)?;
    let wait = query_get(&h.query, "wait").and_then(|v| v.parse().ok()).unwrap_or(IDLE.as_secs()).min(600);
    if let Job::Own { file, key } = &job {
        return see(st, h, b, out, (file, *key), wait);
    }
    let Some(mut input) = job.input(h, b)? else { bail!("the body holds no input") };
    let Some(mut guard) = st.take(Duration::from_secs(wait)) else { bail!("stick: busy with another stream for {wait} s") };
    if guard.intel.is_none() {
        guard.intel = Some(st.firmware().and_then(|f| Stick::with_firmware(&f)).map_err(|e| anyhow!("stick: {e:#}"))?);
    }
    guard.own = None;
    let g = &mut *guard;
    let stick = g.intel.as_mut().expect("just opened");
    let on_stick = |e: anyhow::Error| anyhow!("stick: {e:#}");
    let mut i = 0usize;
    loop {
        g.intel_used = Some(Instant::now());
        let (mut top, mut full) = (None, true);
        let y = match &job {
            Job::Graph { blob, key, shape } => {
                let r = parse_infer_request(&h.query, &h.content_type, &input, *shape).map_err(|e| anyhow!(e))?;
                (top, full) = (Some(r.top), r.full_output);
                stick.run_keyed(*key, blob, &r.input_f16).map_err(on_stick)?.output_f32()
            }
            Job::Matmul { m, k, n, w, bias, relu } => stick.matmul(*m, *k, *n, &floats(&input), w, bias.as_deref(), *relu).map_err(on_stick)?,
            Job::Conv { h, wd, ci, co, k, w, bias } => stick.conv2d(*h, *wd, *ci, *co, *k, &floats(&input), w, bias.as_deref()).map_err(on_stick)?,
            Job::Own { .. } => unreachable!("has its own loop"),
        };
        out.result(i, &y, &stick.last, top, full)?;
        i += 1;
        match job.input(h, b)? {
            Some(v) => input = v,
            None => return Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shave12::monitor::{AnyLink, Link};
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

    #[test]
    fn chunked_and_plain_bodies_read_the_same() {
        let mut a = Vec::new();
        Body::new(&b"4\r\nwave\r\n6;x=1\r\n height\r\n0\r\n\r\n"[..], None, true).read_to_end(&mut a).unwrap_err();
        let mut a = Vec::new();
        Body::new(&b"4\r\nwave\r\n7;x=1\r\n height\r\n0\r\n\r\n"[..], None, true).read_to_end(&mut a).unwrap();
        let mut b = Vec::new();
        Body::new(&b"wave height and more"[..], Some(11), false).read_to_end(&mut b).unwrap();
        assert_eq!((a.as_slice(), b.as_slice()), (&b"wave height"[..], &b"wave height"[..]));
    }

    /// The limit of every other block holds for PPM pictures too, whose sizes stand in the file itself.
    #[test]
    fn a_ppm_over_the_limit_is_refused() {
        let h = read_head(&mut &b"POST /v1/stream?graph=g&format=ppm HTTP/1.1\r\n\r\n"[..]).unwrap().unwrap();
        let mut small = &b"P6 2 1 255\nabcdefP6 1 1 255\nxyz"[..];
        assert_eq!(picture(&h, &mut small).unwrap().unwrap().rgb, b"abcdef");
        assert_eq!(picture(&h, &mut small).unwrap().unwrap().rgb, b"xyz");
        assert!(picture(&h, &mut small).unwrap().is_none());
        let mut large = b"P6 5000 5000 255\n".chain(std::io::repeat(7).take(75_000_000));
        assert!(picture(&h, &mut large).is_err_and(|e| e.to_string().contains("limit")));
    }

    /// A network for our own firmware: two scores of a picture of 8 x 8 pixels.
    fn network() -> Vec<u8> {
        use shave12::shave_nn::compile::{compile, Options, Ranges};
        use shave12::shave_nn::net::{Layer, Net, Op, Shape, Window};
        let win = Window { kh: 8, kw: 8, sh: 1, sw: 1, pad: [0; 4] };
        let op = Op::Conv { win, depthwise: false, weights: vec![0.1; 384], bias: vec![0.0; 2], lo: f32::NEG_INFINITY, hi: f32::INFINITY };
        let net = Net {
            tensors: vec![("x".into(), Shape { c: 3, h: 8, w: 8 }), ("y".into(), Shape { c: 2, h: 1, w: 1 })],
            layers: vec![Layer { name: "all".into(), op, inputs: vec![0], output: 1 }],
            output: 1,
            ..Default::default()
        };
        let mut ranges = Ranges::default();
        ranges.add(&net, &net.run(&[0.5; 192]));
        compile(&net, &ranges, &Options::default()).unwrap().to_bytes()
    }

    /// The service without a socket, its own firmware in the model and Intel's missing; then a request to it: what a client
    /// reads, or why it failed.
    fn state() -> State {
        let cfg = Config { bind: String::new(), firmware: Some("/no/such/file".into()), auto_boot: false, graphs: PathBuf::new(), own_firmware: "model".into(), home: None, peers: vec![] };
        State { cfg, stick: Mutex::default(), boot_error: Mutex::default() }
    }
    fn answer(run: impl FnOnce(&mut Out) -> Result<()>) -> Result<String> {
        let l = TcpListener::bind("127.0.0.1:0")?;
        let mut client = TcpStream::connect(l.local_addr()?)?;
        run(&mut Out { s: l.accept()?.0, started: false, binary: false })?;
        let mut t = String::new();
        client.read_to_string(&mut t)?;
        Ok(t)
    }

    #[test]
    fn a_request_that_cannot_work_leaves_what_is_loaded() {
        let (st, file) = (state(), network());
        let see = |file: &[u8]| {
            let h = read_head(&mut &b"POST /v1/infer?graph=g&format=ppm HTTP/1.1\r\n\r\n"[..])?.unwrap();
            let ppm = [&b"P6 8 8 255\n"[..], &[9; 192]].concat();
            answer(|out| see(&st, &h, &mut &ppm[..], out, (file, graph_key(file)), 0))
        };
        assert!(see(&file).unwrap().contains("\"loaded_graph\":true"));
        assert!(see(&file[..file.len() - 100]).is_err(), "a damaged network");
        assert!(see(&file).unwrap().contains("\"loaded_graph\":false"), "a damaged network took the place of the one that was loaded");
        let h = read_head(&mut &b"POST /v1/matmul?m=1&k=1&n=1 HTTP/1.1\r\n\r\n"[..]).unwrap().unwrap();
        assert!(answer(|out| stream(&st, &h, &mut &[0u8; 8][..], out)).is_err(), "Intel's firmware is missing");
        assert!(see(&file).unwrap().contains("\"loaded_graph\":false"), "work that needs the missing firmware threw the network away");
    }

    #[test]
    fn the_stick_goes_home_when_nobody_needs_it() {
        let mut st = state();
        let dir = std::env::current_exe().unwrap().with_extension("home");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("small.shvn"), network()).unwrap();
        std::fs::write(dir.join("small.graph"), b"x").unwrap();
        st.cfg.graphs = dir.clone();
        assert_eq!(networks(&st), [("small".to_string(), false), ("small".to_string(), true)]);
        st.cfg.home = Some("small".into());
        assert_eq!(networks(&st), [("small".to_string(), true), ("small".to_string(), false)], "ours first");

        assert!(!go_home(&st, "small", false).unwrap(), "no stick");
        st.stick.lock().unwrap().intel_used = Some(Instant::now());
        assert!(!go_home(&st, "small", true).unwrap(), "Intel's firmware was just used");
        st.stick.lock().unwrap().intel_used = Instant::now().checked_sub(HOME_AFTER);
        assert!(go_home(&st, "small", true).unwrap());
        assert!(!go_home(&st, "small", true).unwrap(), "is there already");
        assert!(st.stick.lock().unwrap().own.is_some());
        st.stick.lock().unwrap().own = None;
        assert!(go_home(&st, "missing", true).is_err_and(|e| e.to_string().contains("missing.shvn")));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The model, and like the stick it is gone when it has heard nothing for too long.
    struct Sleepy {
        model: AnyLink,
        heard: Instant,
        gone: Arc<AtomicBool>,
    }
    impl Sleepy {
        fn hear(&mut self) -> Result<(), String> {
            let silence = std::mem::replace(&mut self.heard, Instant::now()).elapsed();
            self.gone.fetch_or(silence > Duration::from_millis(2600), Relaxed);
            if self.gone.load(Relaxed) { Err(format!("the stick has reset itself after {silence:.1?} of silence")) } else { Ok(()) }
        }
    }
    impl Link for Sleepy {
        fn ask(&mut self, q: &[u8]) -> Result<Vec<u8>, String> {
            self.hear()?;
            // the monitor sends back what is no request
            if q[0] >= 0x80 { Ok(q.into()) } else { self.model.ask(q) }
        }
        fn ask_with(&mut self, q: &[u8], data: &[u8]) -> Result<Vec<u8>, String> {
            self.hear()?;
            self.model.ask_with(q, data)
        }
        fn ask_for(&mut self, q: &[u8], n: usize) -> Result<Vec<u8>, String> {
            self.hear()?;
            self.model.ask_for(q, n)
        }
        /// So that nothing looks for a stick to reset on the machine that runs the test.
        fn model(&self) -> bool {
            self.gone.load(Relaxed) || std::thread::panicking()
        }
    }

    #[test]
    fn a_picture_that_comes_late_is_still_seen() {
        struct Pause;
        impl Read for Pause {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                sleep(Duration::from_secs(4));
                Ok(0)
            }
        }
        let (st, file, gone) = (state(), network(), Arc::new(AtomicBool::new(false)));
        let key = graph_key(&file);
        let mut own = Own::load("model", &file, key, || ()).unwrap();
        let link = &mut own.stick.m.link;
        let model = std::mem::replace(link, Box::new(shave12::board::Board::new()));
        *link = Box::new(Sleepy { model, heard: Instant::now(), gone: gone.clone() });
        st.stick.lock().unwrap().own = Some(own);
        let h = read_head(&mut &b"POST /v1/stream?graph=g&format=ppm HTTP/1.1\r\n\r\n"[..]).unwrap().unwrap();
        let ppm = [&b"P6 8 8 255\n"[..], &[9; 192]].concat();
        let said = answer(|out| see(&st, &h, &mut ppm.chain(Pause).chain(&ppm[..]), out, (&file, key), 0));
        gone.store(true, Relaxed);
        assert_eq!(said.map(|t| t.matches("\"loaded_graph\":false").count()).map_err(|e| e.to_string()), Ok(2));
    }

    #[test]
    fn a_body_cut_inside_a_block_is_an_error_and_between_blocks_the_end() {
        let mut b = &[1u8, 2, 3, 4, 5, 6][..];
        assert_eq!(block(&mut b, 4).unwrap().unwrap(), [1, 2, 3, 4]);
        assert!(block(&mut b, 4).is_err());
        assert!(block(&mut &[][..], 4).unwrap().is_none());
        assert!(block(&mut &[][..], MAX_BLOCK + 1).is_err());
    }

    #[test]
    fn heads_are_parsed_and_long_ones_refused() {
        let t = b"POST /v1/matmul?m=1&k=2&n=3 HTTP/1.1\r\nContent-Length: 12\r\nX-Movidius-Hop: 1\r\nExpect: 100-continue\r\n\r\nrest";
        let mut r = &t[..];
        let h = read_head(&mut r).unwrap().unwrap();
        assert_eq!((h.path.as_str(), h.length, h.hop, h.expects_continue, r), ("/v1/matmul", Some(12), true, true, &b"rest"[..]));
        assert_eq!(size(&h.query, "k").unwrap(), 2);
        assert!(size(&h.query, "z").is_err());
        assert!(count(&[65536, 65536]).is_err());
        assert!(read_head(&mut vec![b'a'; MAX_HEAD + 10].as_slice()).is_err());
        assert!(read_head(&mut &b""[..]).unwrap().is_none());
    }
}
