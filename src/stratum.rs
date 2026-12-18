//! Standard KawPoW stratum (the dialect of go-quai's stratum server and hartii-miner :3335, also kawpowminer/T-Rex pools):
//!   -> mining.subscribe, mining.authorize [user, pass]
//!   <- result [null, "<extranonce hex>"], mining.set_target [target64hex], mining.notify [job, header_hash, seed_hash, target, clean, height, bits]
//!   -> mining.submit [worker, job, "0x<nonce16>", "0x<header_hash>", "0x<mix>"]
use crate::json::{self, escape, sanitize_terminal, Json};
use crate::kawpow::{hex_to_32, to_hex};
use crate::miner::{Event, Job};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, PartialEq)]
pub enum Msg {
    Notify { job_id: String, header_hash: [u8; 32], seed_hash: Option<[u8; 32]>, target: Option<[u8; 32]>, clean: bool, height: u64 },
    SetTarget([u8; 32]),
    SetExtranonce(String),
    Response { id: u64, ok: bool, error: Option<String>, result: Json },
    Other(String),
}

fn num_or_str(j: &Json) -> Option<u64> {
    match j {
        Json::Num(n) => Some(*n as u64),
        Json::Str(s) => {
            if let Some(h) = s.strip_prefix("0x") {
                u64::from_str_radix(h, 16).ok()
            } else {
                s.parse().ok()
            }
        }
        _ => None,
    }
}

pub fn parse_line(line: &str) -> Result<Msg, String> {
    let j = json::parse(line)?;
    if let Some(m) = j.get("method").and_then(|m| m.as_str()) {
        let p = j.get("params").and_then(|p| p.as_arr()).cloned().unwrap_or_default();
        return Ok(match m {
            "mining.notify" => {
                let s = |i: usize| p.get(i).and_then(|x| x.as_str()).map(|x| x.to_string());
                let seed_hash = match s(2) {
                    None => None,
                    Some(h) if h.trim().is_empty() => None,
                    Some(h) => Some(hex_to_32(&h).ok_or("notify: seed hash hex")?),
                };
                let target = match s(3) {
                    None => None,
                    Some(h) if h.trim().is_empty() => None,
                    Some(h) => Some(hex_to_32(&h).ok_or("notify: target hex")?),
                };
                Msg::Notify {
                    job_id: s(0).ok_or("notify: job id")?,
                    header_hash: hex_to_32(&s(1).ok_or("notify: header hash")?).ok_or("notify: header hash hex")?,
                    seed_hash,
                    target,
                    clean: p.get(4).and_then(|x| x.as_bool()).unwrap_or(true),
                    height: p.get(5).and_then(num_or_str).ok_or("notify: height")?,
                }
            }
            "mining.set_target" => Msg::SetTarget(hex_to_32(p.get(0).and_then(|x| x.as_str()).ok_or("set_target")?).ok_or("set_target hex")?),
            "mining.set_extranonce" => Msg::SetExtranonce(p.get(0).and_then(|x| x.as_str()).unwrap_or("").to_string()),
            other => Msg::Other(other.to_string()),
        });
    }
    let id = j.get("id").and_then(|i| i.as_f64()).ok_or("response without id")? as u64;
    let result = j.get("result").cloned().unwrap_or(Json::Null);
    let err = match j.get("error") {
        Some(Json::Null) | None => None,
        Some(Json::Arr(a)) => Some(a.iter().map(|x| match x { Json::Str(s) => s.clone(), Json::Num(n) => n.to_string(), _ => String::new() }).collect::<Vec<_>>().join(" ")),
        Some(Json::Str(s)) => Some(s.clone()),
        Some(o) => Some(format!("{:?}", o)),
    };
    let ok = err.is_none() && !matches!(result, Json::Bool(false));
    Ok(Msg::Response { id, ok, error: err, result })
}

pub fn subscribe_req(id: u64) -> String {
    format!("{{\"id\":{},\"method\":\"mining.subscribe\",\"params\":[\"hartii-kawpow/{}\",\"\"]}}\n", id, env!("CARGO_PKG_VERSION"))
}
pub fn authorize_req(id: u64, user: &str, pass: &str) -> String {
    format!("{{\"id\":{},\"method\":\"mining.authorize\",\"params\":[{},{}]}}\n", id, escape(user), escape(pass))
}
pub fn submit_req(id: u64, user: &str, job_id: &str, nonce: u64, header_hash: &[u8; 32], mix: &[u8; 32]) -> String {
    format!(
        "{{\"id\":{},\"method\":\"mining.submit\",\"params\":[{},{},\"0x{:016x}\",\"0x{}\",\"0x{}\"]}}\n",
        id,
        escape(user),
        escape(job_id),
        nonce,
        to_hex(header_hash),
        to_hex(mix)
    )
}

/// Extranonce hex ("" or 1-4 bytes) -> (value, bits)
pub fn parse_extranonce(h: &str) -> (u64, u32) {
    let h = h.strip_prefix("0x").or_else(|| h.strip_prefix("0X")).unwrap_or(h);
    if h.is_empty() || h.len() > 8 || h.len() % 2 != 0 || !h.bytes().all(|b| b.is_ascii_hexdigit()) {
        return (0, 0);
    }
    match u64::from_str_radix(h, 16) {
        Ok(v) => (v, h.len() as u32 * 4),
        Err(_) => (0, 0),
    }
}

pub fn make_job(job_id: String, header_hash: [u8; 32], target: [u8; 32], height: u64, clean: bool, en: (u64, u32)) -> Job {
    Job { id: job_id, header_hash, seed_hash: None, target, height, clean, en_value: en.0, en_bits: en.1 }
}

pub fn make_job_with_seed(job_id: String, header_hash: [u8; 32], seed_hash: Option<[u8; 32]>, target: [u8; 32], height: u64, clean: bool, en: (u64, u32)) -> Job {
    Job { id: job_id, header_hash, seed_hash, target, height, clean, en_value: en.0, en_bits: en.1 }
}

/// Normalize LMT lock option ("0".."3" or "3m"/"6m"/"12m") to canonical lock byte 0..=3.
pub fn parse_lock_tier(raw: &str) -> Result<u8, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "none" | "0m" => Ok(0),
        "1" | "3m" => Ok(1),
        "2" | "6m" => Ok(2),
        "3" | "12m" => Ok(3),
        other => Err(format!("invalid --lock '{}': use 0, 1 (3m), 2 (6m), or 3 (12m)", other)),
    }
}

/// Compose Stratum password combining optional base password, LMT lock tier (`lock=N`), and auto-sell floor (`floor=BPS`).
pub fn build_pass(base: &str, lock: Option<&str>, floor_bps: Option<u32>) -> Result<String, String> {
    let mut parts: Vec<String> = Vec::new();
    let b = base.trim();
    if !b.is_empty() && b != "x" {
        parts.push(b.to_string());
    }
    if let Some(l) = lock {
        let byte = parse_lock_tier(l)?;
        parts.push(format!("lock={}", byte));
    }
    if let Some(f) = floor_bps {
        if f > 3000 {
            return Err(format!("invalid --floor {}: maximum auto-sell discount floor is 3000 bps (30%)", f));
        }
        parts.push(format!("floor={}", f));
    }
    if parts.is_empty() {
        Ok(if b.is_empty() { "x".into() } else { b.to_string() })
    } else {
        Ok(parts.join(","))
    }
}

/// Bounded FIFO job-header ring so reaching 64 jobs never wipes the active or just-preceding job header.
#[derive(Default)]
pub struct JobHeaders {
    order: std::collections::VecDeque<String>,
    map: std::collections::HashMap<String, [u8; 32]>,
}
impl JobHeaders {
    pub fn insert(&mut self, job_id: String, header_hash: [u8; 32], cap: usize) {
        if !self.map.contains_key(&job_id) {
            while self.order.len() >= cap.max(4) {
                if let Some(old) = self.order.pop_front() {
                    self.map.remove(&old);
                }
            }
            self.order.push_back(job_id.clone());
        }
        self.map.insert(job_id, header_hash);
    }
    pub fn get(&self, job_id: &str) -> Option<[u8; 32]> {
        self.map.get(job_id).copied()
    }
    pub fn len(&self) -> usize {
        self.map.len()
    }
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// Bounded O(1) FIFO share deduplication ring: prevents ever submitting duplicate (job_id, nonce) pairs to a Quai node.
#[derive(Default)]
pub struct ShareDedup {
    set: std::collections::HashSet<(String, u64)>,
    order: std::collections::VecDeque<(String, u64)>,
}

impl ShareDedup {
    /// Returns `true` if this `(job_id, nonce)` is new and recorded; `false` if duplicate.
    pub fn check_and_insert(&mut self, job_id: &str, nonce: u64, cap: usize) -> bool {
        let key = (job_id.to_string(), nonce);
        if self.set.contains(&key) {
            return false;
        }
        while self.order.len() >= cap.max(16) {
            if let Some(old) = self.order.pop_front() {
                self.set.remove(&old);
            }
        }
        self.order.push_back(key.clone());
        self.set.insert(key);
        true
    }
}

pub const MAX_LINE_BYTES: usize = 64 * 1024;
pub const MAX_DONOR_HEIGHT: u64 = 14_000_000;

#[derive(Debug, PartialEq, Eq)]
pub enum BoundedLine {
    Line(String),
    TooLong,
    Eof,
}

pub fn read_bounded_line<R: BufRead>(r: &mut R, buf: &mut Vec<u8>, max_len: usize) -> std::io::Result<BoundedLine> {
    loop {
        let avail = r.fill_buf()?;
        if avail.is_empty() {
            if buf.is_empty() {
                return Ok(BoundedLine::Eof);
            }
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            let s = String::from_utf8_lossy(buf).into_owned();
            buf.clear();
            return Ok(BoundedLine::Line(s));
        }
        if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
            if buf.len() + pos > max_len {
                r.consume(pos + 1);
                buf.clear();
                return Ok(BoundedLine::TooLong);
            }
            buf.extend_from_slice(&avail[..pos]);
            r.consume(pos + 1);
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            let s = String::from_utf8_lossy(buf).into_owned();
            buf.clear();
            return Ok(BoundedLine::Line(s));
        }
        if buf.len() + avail.len() > max_len {
            let n = avail.len();
            r.consume(n);
            buf.clear();
            let mut drained = 0usize;
            while drained < max_len {
                let a = match r.fill_buf() {
                    Ok(a) if !a.is_empty() => a,
                    _ => break,
                };
                if let Some(p) = a.iter().position(|&b| b == b'\n') {
                    r.consume(p + 1);
                    break;
                }
                let l = a.len();
                r.consume(l);
                drained += l;
            }
            return Ok(BoundedLine::TooLong);
        }
        let n = avail.len();
        buf.extend_from_slice(avail);
        r.consume(n);
    }
}

/// Normalize a comma-separated list of pool URLs, stripping `stratum+tcp://`, `stratum://`, or `tcp://` on EVERY entry.
pub fn parse_pools(raw: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let item = part.trim();
        if item.is_empty() {
            continue;
        }
        let lower = item.to_ascii_lowercase();
        for tls in ["stratum+ssl://", "stratum+tls://", "stratum2+ssl://", "stratum2+tls://", "ssl://", "tls://", "https://", "wss://"] {
            if lower.starts_with(tls) {
                return Err(format!("TLS pool '{}' is not supported (std TCP only; use stratum+tcp:// or a local TLS proxy)", item));
            }
        }
        let mut stripped = item;
        for prefix in ["stratum2+tcp://", "stratum+tcp://", "stratum://", "tcp://"] {
            if lower.starts_with(prefix) {
                stripped = &item[prefix.len()..];
                break;
            }
        }
        let stripped = stripped.trim().trim_end_matches('/');
        if stripped.contains("://") {
            return Err(format!("unsupported scheme in pool '{}'", item));
        }
        let (host, port_s) = stripped
            .rsplit_once(':')
            .ok_or_else(|| format!("invalid pool '{}': expected host:port", item))?;
        let host = host.trim();
        if host.is_empty() || host.contains('/') || host.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return Err(format!("invalid host in pool '{}'", item));
        }
        let port: u16 = port_s
            .trim()
            .parse()
            .map_err(|_| format!("invalid port in pool '{}': expected 1..65535", item))?;
        if port == 0 {
            return Err(format!("invalid port 0 in pool '{}'", item));
        }
        out.push(format!("{}:{}", host, port));
    }
    if out.is_empty() {
        return Err("at least one --pool host:port is required".into());
    }
    Ok(out)
}

/// Keepalive & pool telemetry RPC understood by both go-quai (10m timeout) and hartii-miner (15m timeout).
pub fn hashrate_req(id: u64, hashrate_hs: u64, worker_id: &[u8; 32]) -> String {
    format!(
        "{{\"id\":{},\"method\":\"eth_submitHashrate\",\"params\":[\"0x{:x}\",\"0x{}\"]}}\n",
        id,
        hashrate_hs,
        to_hex(worker_id)
    )
}

/// Validate donor block height against `MAX_DONOR_HEIGHT` and verify consistency with `seed_hash` (memoized per epoch).
pub fn validate_notify_epoch(
    height: u64,
    seed_hash: Option<&[u8; 32]>,
    cache: &mut Option<(u64, [u8; 32])>,
) -> Result<u64, String> {
    if height > MAX_DONOR_HEIGHT {
        return Err(format!(
            "notify height {} exceeds max KawPoW donor height {}",
            height, MAX_DONOR_HEIGHT
        ));
    }
    let epoch = crate::ethash::epoch_of(height);
    if let Some(got) = seed_hash {
        let want = match cache {
            Some((ep, s)) if *ep == epoch => *s,
            _ => {
                let s = crate::ethash::seed_hash(epoch);
                *cache = Some((epoch, s));
                s
            }
        };
        if got != &want {
            return Err(format!(
                "notify height {} (epoch {}) disagrees with seed_hash (got {}, expected {})",
                height,
                epoch,
                to_hex(got),
                to_hex(&want)
            ));
        }
    }
    Ok(epoch)
}

#[derive(Clone, Debug)]
pub struct SessionTimeouts {
    pub connect: Duration,
    pub read_slice: Duration,
    pub write: Duration,
    pub first_job: Duration,
    pub job_silence: Duration,
    pub keepalive: Duration,
    pub healthy_min: Duration,
    pub initial_backoff: Duration,
    pub max_backoff: Duration,
}

impl Default for SessionTimeouts {
    fn default() -> Self {
        Self {
            connect: Duration::from_secs(10),
            read_slice: Duration::from_secs(5),
            write: Duration::from_secs(15),
            first_job: Duration::from_secs(20),
            job_silence: Duration::from_secs(90),
            keepalive: Duration::from_secs(60),
            healthy_min: Duration::from_secs(30),
            initial_backoff: Duration::from_secs(2),
            max_backoff: Duration::from_secs(30),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PendingReq {
    Submit(String),
    Hashrate,
}

pub struct ClientShared {
    pub writer: Mutex<Option<TcpStream>>,
    pub next_id: AtomicU64,
    pub pending: Mutex<HashMap<u64, PendingReq>>,
    pub accepted: AtomicU64,
    pub rejected: AtomicU64,
    pub latest_hashrate_hs: AtomicU64,
    pub worker_id: [u8; 32],
    pub user: String,
    pub dry_run: bool,
    pub pause_mining: Arc<AtomicBool>,
}

impl ClientShared {
    pub fn new(user: String, dry_run: bool, pause_mining: Arc<AtomicBool>) -> Arc<Self> {
        let wid_seed = format!(
            "{}:{}:{}",
            user,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let worker_id = crate::keccak::keccak256(&wid_seed.as_bytes()[..wid_seed.len().min(120)]);
        Arc::new(Self {
            writer: Mutex::new(None),
            next_id: AtomicU64::new(100),
            pending: Mutex::new(HashMap::new()),
            accepted: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
            latest_hashrate_hs: AtomicU64::new(0),
            worker_id,
            user,
            dry_run,
            pause_mining,
        })
    }

    pub fn submit_share(
        &self,
        job_id: &str,
        nonce: u64,
        header_hash: &[u8; 32],
        mix: &[u8; 32],
        emit: &dyn Fn(&Event),
    ) {
        if self.dry_run {
            emit(&Event::Log(format!(
                "dry-run: share for job {} NOT submitted",
                sanitize_terminal(job_id)
            )));
            return;
        }
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        self.pending
            .lock()
            .unwrap()
            .insert(id, PendingReq::Submit(job_id.to_string()));
        let line = submit_req(id, &self.user, job_id, nonce, header_hash, mix);
        let mut w = self.writer.lock().unwrap();
        match w.as_mut() {
            Some(sock) => {
                if sock.write_all(line.as_bytes()).is_err() {
                    self.pending.lock().unwrap().remove(&id);
                    emit(&Event::Error("submit failed: pool connection lost".into()));
                }
            }
            None => {
                self.pending.lock().unwrap().remove(&id);
                emit(&Event::Error("share found while disconnected: dropped".into()));
            }
        }
    }
}

fn connect_pool(pool: &str, timeout: Duration) -> Result<TcpStream, String> {
    let addrs: Vec<_> = pool
        .to_socket_addrs()
        .map_err(|e| format!("resolve {}: {}", pool, e))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("resolve {}: no socket address", pool));
    }
    let mut last_err = String::new();
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(s) => return Ok(s),
            Err(e) => last_err = e.to_string(),
        }
    }
    Err(format!("connect {}: {}", pool, last_err))
}

#[allow(clippy::too_many_arguments)]
fn run_session(
    pool: &str,
    user: &str,
    pass: &str,
    synth: bool,
    timeouts: &SessionTimeouts,
    sh: &Arc<ClientShared>,
    headers: &Arc<Mutex<JobHeaders>>,
    http_state: &Arc<Mutex<crate::status::HttpState>>,
    job_tx: &std::sync::mpsc::Sender<Job>,
    emit: &(dyn Fn(&Event) + Send + Sync),
    stop: &Arc<AtomicBool>,
) -> Result<(), (String, u64)> {
    let sock = connect_pool(pool, timeouts.connect).map_err(|e| (e, 0u64))?;
    let _ = sock.set_nodelay(true);
    let _ = sock.set_read_timeout(Some(timeouts.read_slice));
    let _ = sock.set_write_timeout(Some(timeouts.write));
    let mut init_w = sock.try_clone().map_err(|e| (e.to_string(), 0u64))?;
    let _ = init_w.set_write_timeout(Some(timeouts.write));
    sh.pending.lock().unwrap().clear();
    init_w
        .write_all(subscribe_req(1).as_bytes())
        .map_err(|e| (format!("subscribe write: {}", e), 0u64))?;
    init_w
        .write_all(authorize_req(2, user, pass).as_bytes())
        .map_err(|e| (format!("authorize write: {}", e), 0u64))?;
    let shared_w = sock.try_clone().map_err(|e| (e.to_string(), 0u64))?;
    let _ = shared_w.set_write_timeout(Some(timeouts.write));
    *sh.writer.lock().unwrap() = Some(shared_w);

    let connected_at = Instant::now();
    let mut last_valid_job: Option<Instant> = None;
    let mut last_keepalive = Instant::now();
    let mut valid_jobs = 0u64;
    let mut authorized = false;
    let mut en = (0u64, 0u32);
    let mut target: Option<[u8; 32]> = None;
    let mut seed_cache: Option<(u64, [u8; 32])> = None;
    let mut reader = BufReader::new(sock);
    let mut line_buf = Vec::with_capacity(1024);

    while !stop.load(Ordering::SeqCst) {
        if valid_jobs == 0 && connected_at.elapsed() >= timeouts.first_job {
            return Err((
                format!(
                    "pool did not send work within {:.1} s",
                    timeouts.first_job.as_secs_f64()
                ),
                0,
            ));
        }
        if let Some(lj) = last_valid_job {
            if lj.elapsed() >= timeouts.job_silence {
                return Err((
                    format!(
                        "pool silent: no new job for {:.1} s",
                        timeouts.job_silence.as_secs_f64()
                    ),
                    valid_jobs,
                ));
            }
        }
        if authorized && last_keepalive.elapsed() >= timeouts.keepalive {
            let id = sh.next_id.fetch_add(1, Ordering::SeqCst);
            sh.pending.lock().unwrap().insert(id, PendingReq::Hashrate);
            let rate = sh.latest_hashrate_hs.load(Ordering::Relaxed);
            let ka = hashrate_req(id, rate, &sh.worker_id);
            let write_res = {
                let mut w = sh.writer.lock().unwrap();
                match w.as_mut() {
                    Some(s) => s.write_all(ka.as_bytes()),
                    None => Err(std::io::Error::new(ErrorKind::NotConnected, "disconnected")),
                }
            };
            if let Err(e) = write_res {
                sh.pending.lock().unwrap().remove(&id);
                return Err((format!("keepalive write failed: {}", e), valid_jobs));
            }
            last_keepalive = Instant::now();
        }

        let line = match read_bounded_line(&mut reader, &mut line_buf, MAX_LINE_BYTES) {
            Ok(BoundedLine::Line(l)) => l,
            Ok(BoundedLine::Eof) => return Err(("pool closed the connection".into(), valid_jobs)),
            Ok(BoundedLine::TooLong) => {
                return Err((
                    format!("pool sent an oversized line (> {} bytes)", MAX_LINE_BYTES),
                    valid_jobs,
                ))
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => continue,
            Err(e) => return Err((e.to_string(), valid_jobs)),
        };

        if stop.load(Ordering::SeqCst) {
            return Ok(());
        }
        if line.trim().is_empty() {
            continue;
        }
        match parse_line(&line) {
            Ok(Msg::Notify {
                job_id,
                header_hash,
                seed_hash,
                target: t,
                clean,
                height,
            }) => {
                if !synth {
                    if let Err(reason) = validate_notify_epoch(height, seed_hash.as_ref(), &mut seed_cache) {
                        emit(&Event::Error(format!(
                            "ignored invalid notify (job {}): {}",
                            sanitize_terminal(&job_id),
                            sanitize_terminal(&reason)
                        )));
                        continue;
                    }
                }
                if let Some(t) = t {
                    target = Some(t);
                }
                let Some(tg) = target else {
                    emit(&Event::Log("notify before any target: ignored".into()));
                    continue;
                };
                {
                    let mut h = headers.lock().unwrap();
                    h.insert(job_id.clone(), header_hash, 64);
                }
                let now = Instant::now();
                valid_jobs += 1;
                last_valid_job = Some(now);
                sh.pause_mining.store(false, Ordering::SeqCst);
                if let Ok(mut g) = http_state.lock() {
                    g.connected = true;
                    g.mining_paused = false;
                    g.last_job_at = Some(now);
                }
                let _ = job_tx.send(make_job_with_seed(
                    job_id,
                    header_hash,
                    seed_hash,
                    tg,
                    height,
                    clean,
                    en,
                ));
            }
            Ok(Msg::SetTarget(t)) => target = Some(t),
            Ok(Msg::SetExtranonce(e)) => en = parse_extranonce(&e),
            Ok(Msg::Response {
                id,
                ok,
                error,
                result,
            }) => match id {
                1 => {
                    if let Some(arr) = result.as_arr() {
                        if let Some(e) = arr.get(1).and_then(|x| x.as_str()) {
                            en = parse_extranonce(e);
                            emit(&Event::Log(format!(
                                "subscribed, extranonce {} ({} bits)",
                                sanitize_terminal(e),
                                en.1
                            )));
                        }
                    }
                }
                2 => {
                    if ok {
                        authorized = true;
                        if let Ok(mut g) = http_state.lock() {
                            g.connected = true;
                        }
                        emit(&Event::Log("authorized".into()));
                    } else {
                        return Err((
                            format!(
                                "authorize refused: {}",
                                sanitize_terminal(&error.unwrap_or_default())
                            ),
                            valid_jobs,
                        ));
                    }
                }
                _ => match sh.pending.lock().unwrap().remove(&id) {
                    Some(PendingReq::Submit(job)) => {
                        let safe_job = sanitize_terminal(&job);
                        if ok {
                            let n = sh.accepted.fetch_add(1, Ordering::Relaxed) + 1;
                            emit(&Event::Log(format!(
                                "share accepted (job {}) total {}",
                                safe_job, n
                            )));
                        } else {
                            let n = sh.rejected.fetch_add(1, Ordering::Relaxed) + 1;
                            let safe_err = sanitize_terminal(&error.unwrap_or_default());
                            emit(&Event::Log(format!(
                                "share REJECTED (job {}): {} total {}",
                                safe_job, safe_err, n
                            )));
                        }
                    }
                    Some(PendingReq::Hashrate) | None => {}
                },
            },
            Ok(Msg::Other(m)) => emit(&Event::Log(format!(
                "ignored pool method {}",
                sanitize_terminal(&m)
            ))),
            Err(e) => {
                let preview: String = line.chars().take(120).collect();
                emit(&Event::Log(format!(
                    "unparsable pool line ({}): {}",
                    sanitize_terminal(&e),
                    sanitize_terminal(&preview)
                )));
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_pool_loop(
    pools: &[String],
    user: &str,
    pass: &str,
    synth: bool,
    timeouts: &SessionTimeouts,
    sh: &Arc<ClientShared>,
    headers: &Arc<Mutex<JobHeaders>>,
    http_state: &Arc<Mutex<crate::status::HttpState>>,
    job_tx: &std::sync::mpsc::Sender<Job>,
    emit: &(dyn Fn(&Event) + Send + Sync),
    stop: &Arc<AtomicBool>,
) {
    if pools.is_empty() {
        return;
    }
    let mut backoff = timeouts.initial_backoff;
    let mut pool_idx = 0usize;
    let mut consec_fail = 0u32;

    while !stop.load(Ordering::SeqCst) {
        let active_pool = &pools[pool_idx];
        sh.pause_mining.store(true, Ordering::SeqCst);
        if let Ok(mut g) = http_state.lock() {
            g.pool = sanitize_terminal(active_pool);
            g.connected = false;
            g.mining_paused = true;
        }
        let session_started = Instant::now();
        let res = run_session(
            active_pool,
            user,
            pass,
            synth,
            timeouts,
            sh,
            headers,
            http_state,
            job_tx,
            emit,
            stop,
        );
        *sh.writer.lock().unwrap() = None;
        sh.pause_mining.store(true, Ordering::SeqCst);
        if let Ok(mut g) = http_state.lock() {
            g.connected = false;
            g.mining_paused = true;
        }
        match res {
            Ok(()) => {
                consec_fail = 0;
                if stop.load(Ordering::SeqCst) {
                    break;
                }
            }
            Err((e, valid_jobs)) => {
                emit(&Event::Error(format!(
                    "pool session ({}): {}",
                    sanitize_terminal(active_pool),
                    sanitize_terminal(&e)
                )));
                if valid_jobs > 0 && session_started.elapsed() >= timeouts.healthy_min {
                    backoff = timeouts.initial_backoff;
                    consec_fail = 1;
                } else {
                    consec_fail += 1;
                }
            }
        }
        if pools.len() > 1 && consec_fail >= 2 {
            pool_idx = (pool_idx + 1) % pools.len();
            consec_fail = 0;
            backoff = timeouts.initial_backoff;
            if let Ok(mut g) = http_state.lock() {
                g.failovers += 1;
                g.pool = sanitize_terminal(&pools[pool_idx]);
            }
            emit(&Event::Log(format!(
                "pool failover -> {}",
                sanitize_terminal(&pools[pool_idx])
            )));
        }
        if stop.load(Ordering::SeqCst) {
            break;
        }
        emit(&Event::Log(format!(
            "reconnecting in {:.1} s",
            backoff.as_secs_f64()
        )));
        let sleep_step = Duration::from_millis(20).min(backoff.max(Duration::from_millis(1)));
        let deadline = Instant::now() + backoff;
        while Instant::now() < deadline {
            if stop.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(sleep_step);
        }
        backoff = (backoff * 2).min(timeouts.max_backoff);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lmt_pass_and_fifo_headers() {
        assert_eq!(build_pass("x", None, None).unwrap(), "x");
        assert_eq!(build_pass("x", Some("12m"), Some(1200)).unwrap(), "lock=3,floor=1200");
        assert_eq!(build_pass("d=65536", Some("6m"), None).unwrap(), "d=65536,lock=2");
        assert!(build_pass("x", Some("9m"), None).is_err());
        assert!(build_pass("x", Some("3"), Some(3500)).is_err());

        let mut ring = JobHeaders::default();
        for i in 0..70u32 {
            ring.insert(format!("j{}", i), [i as u8; 32], 64);
        }
        assert_eq!(ring.len(), 64);
        assert!(ring.get("j0").is_none());
        assert_eq!(ring.get("j69"), Some([69u8; 32]));
        assert_eq!(ring.get("j68"), Some([68u8; 32]));

        let mut dd = ShareDedup::default();
        assert!(dd.check_and_insert("j1", 42, 64));
        assert!(!dd.check_and_insert("j1", 42, 64));
        assert!(dd.check_and_insert("j1", 43, 64));
        assert!(dd.check_and_insert("j2", 42, 64));
    }
    #[test]
    fn notify_and_response() {
        let h = "ab".repeat(32);
        let t = format!("{}{}", "00000001", "f".repeat(56));
        let m = parse_line(&format!("{{\"id\":null,\"method\":\"mining.notify\",\"params\":[\"j1\",\"{}\",\"{}\",\"{}\",true,4669902,\"1b0aae4a\"]}}", h, h, t)).unwrap();
        match m {
            Msg::Notify { job_id, height, clean, target, .. } => {
                assert_eq!(job_id, "j1");
                assert_eq!(height, 4669902);
                assert!(clean);
                assert_eq!(target.unwrap()[3], 1);
            }
            _ => panic!(),
        }
        match parse_line("{\"id\":5,\"result\":false,\"error\":[23,\"Low difficulty share\",null]}").unwrap() {
            Msg::Response { id, ok, error, .. } => {
                assert_eq!(id, 5);
                assert!(!ok);
                assert!(error.unwrap().contains("Low difficulty"));
            }
            _ => panic!(),
        }
        assert_eq!(parse_extranonce("7f"), (0x7f, 8));
        assert_eq!(parse_extranonce(""), (0, 0));
        assert!(submit_req(7, "a.b", "j", 0xabc, &[1; 32], &[2; 32]).contains("\"0x0000000000000abc\""));
    }

    #[test]
    fn parse_pools_strips_schemes_on_all_entries_and_rejects_bad() {
        let got = parse_pools("stratum+tcp://p1.example:3335, stratum+tcp://p2.example:3336, stratum://p3.example:3337, tcp://127.0.0.1:3335").expect("valid multi-pool list");
        assert_eq!(got, vec!["p1.example:3335", "p2.example:3336", "p3.example:3337", "127.0.0.1:3335"]);
        assert!(parse_pools("").is_err());
        assert!(parse_pools(" , ").is_err());
        assert!(parse_pools("missingport.example").is_err());
        assert!(parse_pools("stratum+ssl://tls.example:3335").is_err());
    }

    #[test]
    fn read_bounded_line_caps_64kib_and_handles_non_utf8() {
        let mut raw = Vec::new();
        raw.extend_from_slice(b"{\"ok\":1}\r\n");
        raw.extend_from_slice(&vec![b'x'; MAX_LINE_BYTES + 32]);
        raw.push(b'\n');
        raw.extend_from_slice(b"{\"msg\":\"hi\xff\"}\n");
        let mut cur = std::io::Cursor::new(raw);
        let mut buf = Vec::new();
        assert_eq!(read_bounded_line(&mut cur, &mut buf, MAX_LINE_BYTES).unwrap(), BoundedLine::Line("{\"ok\":1}".into()));
        assert_eq!(read_bounded_line(&mut cur, &mut buf, MAX_LINE_BYTES).unwrap(), BoundedLine::TooLong);
        match read_bounded_line(&mut cur, &mut buf, MAX_LINE_BYTES).unwrap() {
            BoundedLine::Line(s) => assert!(s.starts_with("{\"msg\":\"hi")),
            other => panic!("expected recovery line after oversize, got {:?}", other),
        }
        assert_eq!(read_bounded_line(&mut cur, &mut buf, MAX_LINE_BYTES).unwrap(), BoundedLine::Eof);
    }

    #[test]
    fn parse_line_rejects_non_ascii_hex_bad_seed_and_bad_extranonce() {
        let bad64 = format!("\u{20ac}{}", "a".repeat(61));
        assert!(parse_line(&format!("{{\"id\":null,\"method\":\"mining.set_target\",\"params\":[\"{}\"]}}", bad64)).is_err());
        assert!(parse_line(&format!("{{\"id\":null,\"method\":\"mining.notify\",\"params\":[\"j1\",\"{}\",\"\",\"\",true,100,\"1b00ffff\"]}}", bad64)).is_err());
        let good64 = "ab".repeat(32);
        assert!(parse_line(&format!("{{\"id\":null,\"method\":\"mining.notify\",\"params\":[\"j1\",\"{}\",\"not_valid_seed_hex\",\"{}\",true,100,\"1b00ffff\"]}}", good64, good64)).is_err());
        assert_eq!(parse_extranonce("zz"), (0, 0));
        assert_eq!(parse_extranonce("+1"), (0, 0));
    }

    #[test]
    fn validate_notify_epoch_enforces_height_cap_and_seed_hash() {
        let mut cache = None;
        assert!(validate_notify_epoch(MAX_DONOR_HEIGHT + 1, None, &mut cache).is_err());
        assert!(validate_notify_epoch(7500u64 << 47, None, &mut cache).is_err());
        let real_seed_0 = crate::ethash::seed_hash(0);
        let real_seed_1 = crate::ethash::seed_hash(1);
        assert_eq!(validate_notify_epoch(100, Some(&real_seed_0), &mut cache).unwrap(), 0);
        assert!(validate_notify_epoch(100, Some(&real_seed_1), &mut cache).is_err(), "mismatched seed_hash must be rejected");
        assert_eq!(validate_notify_epoch(7500, Some(&real_seed_1), &mut cache).unwrap(), 1);
    }

    #[test]
    fn silent_pool_fails_over_and_keepalive_does_not_inflate_shares() {
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;
        use std::sync::{atomic::{AtomicBool, Ordering}, mpsc::channel, Arc, Mutex};
        use std::time::Duration;

        // Pool 1: accepts connection, answers subscribe+authorize, then stays silent (no mining.notify)
        let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
        l1.set_nonblocking(true).unwrap();
        let p1 = l1.local_addr().unwrap().port();
        let h1 = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut accepted = 0;
            while accepted < 2 && Instant::now() < deadline {
                match l1.accept() {
                    Ok((mut sock, _)) => {
                        accepted += 1;
                        let _ = sock.set_nonblocking(false);
                        let _ = sock.set_read_timeout(Some(Duration::from_millis(400)));
                        let mut r = BufReader::new(sock.try_clone().unwrap());
                        let mut line = String::new();
                        while r.read_line(&mut line).unwrap_or(0) > 0 {
                            if line.contains("mining.subscribe") {
                                let _ = sock.write_all(b"{\"id\":1,\"result\":[null,\"01\"],\"error\":null}\n");
                            } else if line.contains("mining.authorize") {
                                let _ = sock.write_all(b"{\"id\":2,\"result\":true,\"error\":null}\n");
                                break;
                            }
                            line.clear();
                        }
                        // stay open & silent longer than healthy_min so old buggy code reset consec_fail=0!
                        std::thread::sleep(Duration::from_millis(260));
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(10)),
                    Err(_) => break,
                }
            }
        });

        // Pool 2: answers subscribe+authorize, sends valid epoch-0 mining.notify, receives eth_submitHashrate keepalive & replies true
        let l2 = TcpListener::bind("127.0.0.1:0").unwrap();
        l2.set_nonblocking(true).unwrap();
        let p2 = l2.local_addr().unwrap().port();
        let saw_keepalive = Arc::new(AtomicBool::new(false));
        let saw_ka2 = saw_keepalive.clone();
        let saw_submit = Arc::new(AtomicBool::new(false));
        let saw_sub2 = saw_submit.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_p2 = stop.clone();
        let h2 = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                match l2.accept() {
                    Ok((mut sock, _)) => {
                        let _ = sock.set_nonblocking(false);
                        let _ = sock.set_read_timeout(Some(Duration::from_millis(800)));
                        let mut r = BufReader::new(sock.try_clone().unwrap());
                        let mut line = String::new();
                        let seed0 = to_hex(&crate::ethash::seed_hash(0));
                        let hh = "11".repeat(32);
                        let tg = format!("00000001{}", "f".repeat(56));
                        while r.read_line(&mut line).unwrap_or(0) > 0 {
                            if line.contains("mining.subscribe") {
                                let _ = sock.write_all(b"{\"id\":1,\"result\":[null,\"02\"],\"error\":null}\n");
                            } else if line.contains("mining.authorize") {
                                let _ = sock.write_all(b"{\"id\":2,\"result\":true,\"error\":null}\n");
                                let notify = format!("{{\"id\":null,\"method\":\"mining.notify\",\"params\":[\"job_p2\",\"{}\",\"{}\",\"{}\",true,120,\"1b00ffff\"]}}\n", hh, seed0, tg);
                                let _ = sock.write_all(notify.as_bytes());
                            } else if line.contains("mining.submit") {
                                saw_sub2.store(true, Ordering::SeqCst);
                            } else if line.contains("eth_submitHashrate") {
                                if let Ok(j) = crate::json::parse(&line) {
                                    let id = j.get("id").and_then(|x| x.as_f64()).unwrap_or(0.0) as u64;
                                    let _ = sock.write_all(format!("{{\"id\":{},\"result\":true,\"error\":null}}\n", id).as_bytes());
                                    saw_ka2.store(true, Ordering::SeqCst);
                                    std::thread::sleep(Duration::from_millis(60));
                                    stop_p2.store(true, Ordering::SeqCst);
                                    break;
                                }
                            }
                            line.clear();
                        }
                        break;
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(10)),
                    Err(_) => break,
                }
            }
        });

        let pools = vec![format!("127.0.0.1:{}", p1), format!("127.0.0.1:{}", p2)];
        let pause = Arc::new(AtomicBool::new(true));
        let sh = ClientShared::new("0x00112233445566778899aabbccddeeff00112233.rig1".into(), true, pause.clone());
        sh.latest_hashrate_hs.store(1_500_000, Ordering::Relaxed);
        let headers = Arc::new(Mutex::new(JobHeaders::default()));
        let http_state = Arc::new(Mutex::new(crate::status::HttpState::default()));
        let (job_tx, job_rx) = channel();
        let timeouts = SessionTimeouts {
            connect: Duration::from_millis(500),
            read_slice: Duration::from_millis(40),
            write: Duration::from_millis(500),
            first_job: Duration::from_millis(160),
            job_silence: Duration::from_millis(400),
            keepalive: Duration::from_millis(80),
            healthy_min: Duration::from_millis(100),
            initial_backoff: Duration::from_millis(20),
            max_backoff: Duration::from_millis(50),
        };
        run_pool_loop(&pools, &sh.user.clone(), "x", false, &timeouts, &sh, &headers, &http_state, &job_tx, &|_| {}, &stop);
        let _ = h1.join();
        let _ = h2.join();

        let got_job = job_rx.try_recv().expect("must fail over to pool 2 and receive job_p2");
        assert_eq!(got_job.id, "job_p2");
        assert!(saw_keepalive.load(Ordering::SeqCst), "pool 2 must receive eth_submitHashrate keepalive");
        assert_eq!(sh.accepted.load(Ordering::Relaxed), 0, "eth_submitHashrate ack must NEVER increment accepted shares");
        // Also verify dry_run submit_share never writes mining.submit
        sh.submit_share("job_p2", 42, &[0x11; 32], &[0x22; 32], &|_| {});
        assert!(!saw_submit.load(Ordering::SeqCst), "dry_run must NEVER write mining.submit");
        assert!(pause.load(Ordering::SeqCst), "after session disconnect/stop, pause_mining must be re-engaged");
        assert_eq!(http_state.lock().unwrap().failovers, 1, "must record 1 failover");
    }
}
