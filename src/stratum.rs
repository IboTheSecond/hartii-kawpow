//! Standard KawPoW stratum (the dialect of go-quai's stratum server and hartii-miner :3335, also kawpowminer/T-Rex pools):
//!   -> mining.subscribe, mining.authorize [user, pass]
//!   <- result [null, "<extranonce hex>"], mining.set_target [target64hex], mining.notify [job, header_hash, seed_hash, target, clean, height, bits]
//!   -> mining.submit [worker, job, "0x<nonce16>", "0x<header_hash>", "0x<mix>"]
use crate::json::{self, escape, Json};
use crate::kawpow::{hex_to_32, to_hex};
use crate::miner::Job;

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
                Msg::Notify {
                    job_id: s(0).ok_or("notify: job id")?,
                    header_hash: hex_to_32(&s(1).ok_or("notify: header hash")?).ok_or("notify: header hash hex")?,
                    seed_hash: s(2).and_then(|h| hex_to_32(&h)),
                    target: s(3).and_then(|h| hex_to_32(&h)),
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
    let h = h.trim_start_matches("0x");
    if h.is_empty() || h.len() > 8 || h.len() % 2 != 0 {
        return (0, 0);
    }
    (u64::from_str_radix(h, 16).unwrap_or(0), h.len() as u32 * 4)
}

pub fn make_job(job_id: String, header_hash: [u8; 32], target: [u8; 32], height: u64, clean: bool, en: (u64, u32)) -> Job {
    Job { id: job_id, header_hash, target, height, clean, en_value: en.0, en_bits: en.1 }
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
}
