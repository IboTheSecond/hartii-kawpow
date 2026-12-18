//! Localhost-only (127.0.0.1) HTTP JSON status server for hartii-hub and dashboards. Zero dependencies.
use crate::json::escape;
use crate::miner::Status;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug, Default)]
pub struct HttpState {
    pub version: &'static str,
    pub pool: String,
    pub connected: bool,
    pub mining_paused: bool,
    pub miner_alive: bool,
    pub last_job_at: Option<std::time::Instant>,
    pub last_miner_tick: Option<std::time::Instant>,
    pub status_secs: u64,
    pub job_timeout_s: u64,
    pub failovers: u64,
    pub accepted: u64,
    pub rejected: u64,
    pub shares_stale: u64,
    pub dups_dropped: u64,
    pub subgroup_shuffle: bool,
    pub status: Status,
}

impl HttpState {
    pub fn check_health(&self, now: std::time::Instant) -> (bool, &'static str) {
        if !self.miner_alive {
            return (false, "miner_stopped");
        }
        if !self.connected {
            return (false, "pool_disconnected");
        }
        let job_to = if self.job_timeout_s == 0 { 120 } else { self.job_timeout_s };
        match self.last_job_at {
            None => return (false, "waiting_for_job"),
            Some(t) if now.saturating_duration_since(t) > std::time::Duration::from_secs(job_to) => {
                return (false, "job_stale");
            }
            Some(_) => {}
        }
        let tick_to = (self.status_secs.max(1) * 3).max(30);
        if let Some(mt) = self.last_miner_tick {
            if now.saturating_duration_since(mt) > std::time::Duration::from_secs(tick_to) {
                return (false, "miner_stalled");
            }
        }
        if self.status.gpu_invalid > 0 {
            return (false, "gpu_invalid");
        }
        (true, "ok")
    }

    pub fn to_json(&self) -> String {
        let now = std::time::Instant::now();
        let (healthy, reason) = self.check_health(now);
        let job_age = match self.last_job_at {
            Some(t) => now.saturating_duration_since(t).as_secs().to_string(),
            None => "null".into(),
        };
        let s = &self.status;
        let stale = self.shares_stale.max(s.shares_stale);
        format!(
            concat!(
                "{{\"version\":{},\"engine\":\"rust-vulkan-kawpow\",\"subgroup_shuffle\":{},\"pool\":{},",
                "\"connected\":{},\"mining_paused\":{},\"miner_alive\":{},\"healthy\":{},\"health_reason\":{},",
                "\"last_job_age_s\":{},\"failovers\":{},",
                "\"hashrate_hs\":{:.0},\"steady_hashrate_hs\":{:.0},\"avg_hashrate_hs\":{:.0},\"hashes\":{},",
                "\"shares_found\":{},\"shares_stale\":{},\"accepted\":{},\"rejected\":{},\"dups_dropped\":{},\"gpu_invalid\":{},\"dropped_results\":{},",
                "\"height\":{},\"period\":{},\"epoch\":{},\"batch\":{},",
                "\"uptime_s\":{:.0},\"kernel_stalls\":{}}}\n"
            ),
            escape(self.version),
            self.subgroup_shuffle,
            escape(&self.pool),
            self.connected,
            self.mining_paused,
            self.miner_alive,
            healthy,
            escape(reason),
            job_age,
            self.failovers,
            s.hashrate,
            s.steady_hashrate,
            s.avg_hashrate,
            s.hashes,
            s.shares_found,
            stale,
            self.accepted,
            self.rejected,
            self.dups_dropped,
            s.gpu_invalid,
            s.dropped_results,
            s.height,
            s.period,
            s.epoch,
            s.batch,
            s.uptime_s,
            s.kernel_stalls,
        )
    }

    pub fn to_prometheus(&self) -> String {
        let now = std::time::Instant::now();
        let (healthy, _) = self.check_health(now);
        let s = &self.status;
        let stale = self.shares_stale.max(s.shares_stale);
        let mut out = format!(
            concat!(
                "# TYPE hartii_kawpow_hashrate_hs gauge\nhartii_kawpow_hashrate_hs {:.0}\n",
                "# TYPE hartii_kawpow_steady_hashrate_hs gauge\nhartii_kawpow_steady_hashrate_hs {:.0}\n",
                "# TYPE hartii_kawpow_avg_hashrate_hs gauge\nhartii_kawpow_avg_hashrate_hs {:.0}\n",
                "# TYPE hartii_kawpow_pool_connected gauge\nhartii_kawpow_pool_connected {}\n",
                "# TYPE hartii_kawpow_mining_paused gauge\nhartii_kawpow_mining_paused {}\n",
                "# TYPE hartii_kawpow_healthy gauge\nhartii_kawpow_healthy {}\n",
                "# TYPE hartii_kawpow_failovers_total counter\nhartii_kawpow_failovers_total {}\n",
                "# TYPE hartii_kawpow_hashes_total counter\nhartii_kawpow_hashes_total {}\n",
                "# TYPE hartii_kawpow_shares_total counter\n",
                "hartii_kawpow_shares_total{{result=\"found\"}} {}\n",
                "hartii_kawpow_shares_total{{result=\"accepted\"}} {}\n",
                "hartii_kawpow_shares_total{{result=\"rejected\"}} {}\n",
                "hartii_kawpow_shares_total{{result=\"stale\"}} {}\n",
                "hartii_kawpow_shares_total{{result=\"duplicate_dropped\"}} {}\n",
                "hartii_kawpow_shares_total{{result=\"gpu_invalid\"}} {}\n",
                "# TYPE hartii_kawpow_dropped_results_total counter\nhartii_kawpow_dropped_results_total {}\n",
                "# TYPE hartii_kawpow_height gauge\nhartii_kawpow_height {}\n",
                "# TYPE hartii_kawpow_epoch gauge\nhartii_kawpow_epoch {}\n",
                "# TYPE hartii_kawpow_period gauge\nhartii_kawpow_period {}\n",
                "# TYPE hartii_kawpow_batch gauge\nhartii_kawpow_batch {}\n",
                "# TYPE hartii_kawpow_kernel_stalls_total counter\nhartii_kawpow_kernel_stalls_total {}\n",
                "# TYPE hartii_kawpow_uptime_seconds gauge\nhartii_kawpow_uptime_seconds {:.0}\n"
            ),
            s.hashrate,
            s.steady_hashrate,
            s.avg_hashrate,
            u8::from(self.connected),
            u8::from(self.mining_paused),
            u8::from(healthy),
            self.failovers,
            s.hashes,
            s.shares_found,
            self.accepted,
            self.rejected,
            stale,
            self.dups_dropped,
            s.gpu_invalid,
            s.dropped_results,
            s.height,
            s.epoch,
            s.period,
            s.batch,
            s.kernel_stalls,
            s.uptime_s
        );
        if let Some(t) = self.last_job_at {
            let age_s = now.saturating_duration_since(t).as_secs();
            out.push_str(&format!(
                "# TYPE hartii_kawpow_last_job_age_s gauge\nhartii_kawpow_last_job_age_s {}\n",
                age_s
            ));
        }
        out
    }
}

fn route_path(first: &str) -> Option<&str> {
    let mut parts = first.split_whitespace();
    let method = parts.next()?;
    let target = parts.next()?;
    if method != "GET" {
        return None;
    }
    Some(target.split_once('?').map(|(p, _)| p).unwrap_or(target))
}

fn is_allowed_host(req: &str) -> bool {
    for line in req.lines().skip(1) {
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("host") {
                let raw = v.trim();
                let host = if let Some(rest) = raw.strip_prefix('[') {
                    rest.split_once(']').map(|(h, _)| h).unwrap_or(raw)
                } else {
                    raw.split(':').next().unwrap_or(raw)
                };
                return host.eq_ignore_ascii_case("127.0.0.1")
                    || host.eq_ignore_ascii_case("localhost")
                    || host == "::1";
            }
        }
    }
    true
}

pub fn spawn(port: u16, state: Arc<Mutex<HttpState>>) -> Result<(), String> {
    spawn_bound(port, state).map(|_| ())
}

pub fn spawn_bound(port: u16, state: Arc<Mutex<HttpState>>) -> Result<u16, String> {
    let listener = TcpListener::bind(("127.0.0.1", port))
        .map_err(|e| format!("http status bind 127.0.0.1:{}: {}", port, e))?;
    let local_port = listener.local_addr().map_err(|e| e.to_string())?.port();
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let mut stream = match conn {
                Ok(s) => s,
                Err(_) => continue,
            };
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
            let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(2)));
            let mut buf = [0u8; 1024];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = std::str::from_utf8(&buf[..n]).unwrap_or("");
            let first = req.lines().next().unwrap_or("");
            let route = route_path(first);
            let (status, ctype, body) = if !is_allowed_host(req) {
                ("403 Forbidden", "application/json", "{\"error\":\"forbidden host\"}\n".into())
            } else if route == Some("/metrics") {
                let body = state.lock().map(|g| g.to_prometheus()).unwrap_or_default();
                ("200 OK", "text/plain; version=0.0.4", body)
            } else if route == Some("/health") {
                let (ok, reason, gpu_invalid) = state
                    .lock()
                    .map(|g| {
                        let (ok, reason) = g.check_health(std::time::Instant::now());
                        (ok, reason, g.status.gpu_invalid)
                    })
                    .unwrap_or((false, "state_poisoned", 0));
                if ok {
                    ("200 OK", "application/json", "{\"healthy\":true,\"reason\":\"ok\",\"gpu_invalid\":0}\n".into())
                } else {
                    (
                        "503 Service Unavailable",
                        "application/json",
                        format!("{{\"healthy\":false,\"reason\":{},\"gpu_invalid\":{}}}\n", escape(reason), gpu_invalid),
                    )
                }
            } else if matches!(route, Some("/status") | Some("/api/status") | Some("/")) {
                let body = state.lock().map(|g| g.to_json()).unwrap_or_else(|_| "{}\n".into());
                ("200 OK", "application/json", body)
            } else {
                ("404 Not Found", "application/json", "{\"error\":\"not found\"}\n".into())
            };
            let resp = format!(
                "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                status,
                ctype,
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });
    Ok(local_port)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpStream;
    use std::time::{Duration, Instant};

    #[test]
    fn http_state_json_is_well_formed() {
        let now = Instant::now();
        let st = HttpState {
            version: "0.6.0",
            pool: "127.0.0.1:3335".into(),
            connected: true,
            mining_paused: false,
            miner_alive: true,
            last_job_at: Some(now),
            last_miner_tick: Some(now),
            status_secs: 10,
            job_timeout_s: 90,
            failovers: 0,
            accepted: 2,
            rejected: 0,
            shares_stale: 3,
            dups_dropped: 0,
            subgroup_shuffle: true,
            status: Status {
                hashrate: 24_500_000.0,
                avg_hashrate: 24_100_000.0,
                hashes: 1_000_000,
                shares_found: 5,
                shares_stale: 3,
                gpu_invalid: 0,
                dropped_results: 7,
                height: 4669902,
                period: 1556634,
                epoch: 622,
                batch: 65536,
                uptime_s: 30.0,
                kernel_stalls: 0,
                ..Status::default()
            },
        };
        let j = st.to_json();
        assert!(j.contains("\"version\":\"0.6.0\""));
        assert!(j.contains("\"subgroup_shuffle\":true"));
        assert!(j.contains("\"hashrate_hs\":24500000"));
        assert!(j.contains("\"epoch\":622"));
        assert!(j.contains("\"shares_stale\":3"));
        assert!(j.contains("\"connected\":true"), "status JSON must report connected state: {}", j);
        assert!(j.contains("\"healthy\":true"), "status JSON must report healthy state: {}", j);
        let p = st.to_prometheus();
        assert!(p.contains("hartii_kawpow_hashrate_hs 24500000"));
        assert!(p.contains("hartii_kawpow_shares_total{result=\"accepted\"} 2"));
        assert!(p.contains("hartii_kawpow_shares_total{result=\"stale\"} 3"));
        assert!(p.contains("hartii_kawpow_dropped_results_total 7"));
        assert!(p.contains("hartii_kawpow_height 4669902"));
        assert!(p.contains("hartii_kawpow_batch 65536"));
        assert!(p.contains("hartii_kawpow_last_job_age_s "));
        assert!(p.contains("hartii_kawpow_pool_connected 1"));
    }

    #[test]
    fn health_endpoint_reflects_connection_and_guards_host() {
        let now = Instant::now();
        let state = Arc::new(Mutex::new(HttpState {
            version: "0.6.0",
            pool: "127.0.0.1:3335".into(),
            connected: false,
            mining_paused: true,
            miner_alive: true,
            last_job_at: None,
            last_miner_tick: Some(now),
            status_secs: 10,
            job_timeout_s: 90,
            ..HttpState::default()
        }));
        assert!(!state.lock().unwrap().check_health(now).0, "disconnected state must be unhealthy");
        let port = spawn_bound(0, state.clone()).expect("bind ephemeral status server");

        let get = |path: &str, host: &str| -> String {
            let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            s.write_all(format!("GET {} HTTP/1.1\r\nHost: {}\r\n\r\n", path, host).as_bytes()).unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).unwrap();
            out
        };

        let r_disc = get("/health", &format!("127.0.0.1:{}", port));
        assert!(r_disc.starts_with("HTTP/1.1 503"), "disconnected /health must return 503, got: {}", r_disc);

        {
            let mut g = state.lock().unwrap();
            g.connected = true;
            g.mining_paused = false;
            g.last_job_at = Some(Instant::now());
            g.last_miner_tick = Some(Instant::now());
        }
        let host = format!("127.0.0.1:{}", port);
        let r_ok = get("/health?probe=1", &host);
        assert!(r_ok.starts_with("HTTP/1.1 200"), "connected+fresh /health must return 200, got: {}", r_ok);
        assert!(get("/status?x=1", &host).starts_with("HTTP/1.1 200"));
        assert!(get("/api/status?foo=bar", &host).starts_with("HTTP/1.1 200"));
        assert!(get("/?a=b", &host).starts_with("HTTP/1.1 200"));
        assert!(get("/metrics?format=prom", &host).starts_with("HTTP/1.1 200"));
        assert!(get("/status2?x=1", &host).starts_with("HTTP/1.1 404"));

        state.lock().unwrap().status.gpu_invalid = 2;
        let r_inv = get("/health", &host);
        assert!(r_inv.starts_with("HTTP/1.1 503"), "gpu_invalid > 0 must return 503, got: {}", r_inv);
        assert!(r_inv.contains("\"reason\":\"gpu_invalid\"") && r_inv.contains("\"gpu_invalid\":2"), "unexpected /health body: {}", r_inv);

        let r_evil = get("/status", "evil.attacker.example");
        assert!(r_evil.starts_with("HTTP/1.1 403"), "DNS rebinding foreign Host must be rejected with 403, got: {}", r_evil);
    }
}
