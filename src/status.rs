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
    pub accepted: u64,
    pub rejected: u64,
    pub dups_dropped: u64,
    pub subgroup_shuffle: bool,
    pub status: Status,
}

impl HttpState {
    pub fn to_json(&self) -> String {
        let s = &self.status;
        format!(
            concat!(
                "{{\"version\":{},\"engine\":\"rust-vulkan-kawpow\",\"subgroup_shuffle\":{},\"pool\":{},",
                "\"hashrate_hs\":{:.0},\"avg_hashrate_hs\":{:.0},\"hashes\":{},",
                "\"shares_found\":{},\"accepted\":{},\"rejected\":{},\"dups_dropped\":{},\"gpu_invalid\":{},\"dropped_results\":{},",
                "\"height\":{},\"period\":{},\"epoch\":{},\"batch\":{},",
                "\"uptime_s\":{:.0},\"kernel_stalls\":{}}}\n"
            ),
            escape(self.version),
            self.subgroup_shuffle,
            escape(&self.pool),
            s.hashrate,
            s.avg_hashrate,
            s.hashes,
            s.shares_found,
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
        let s = &self.status;
        format!(
            concat!(
                "# TYPE hartii_kawpow_hashrate_hs gauge\nhartii_kawpow_hashrate_hs {:.0}\n",
                "# TYPE hartii_kawpow_avg_hashrate_hs gauge\nhartii_kawpow_avg_hashrate_hs {:.0}\n",
                "# TYPE hartii_kawpow_hashes_total counter\nhartii_kawpow_hashes_total {}\n",
                "# TYPE hartii_kawpow_shares_total counter\n",
                "hartii_kawpow_shares_total{{result=\"found\"}} {}\n",
                "hartii_kawpow_shares_total{{result=\"accepted\"}} {}\n",
                "hartii_kawpow_shares_total{{result=\"rejected\"}} {}\n",
                "hartii_kawpow_shares_total{{result=\"duplicate_dropped\"}} {}\n",
                "hartii_kawpow_shares_total{{result=\"gpu_invalid\"}} {}\n",
                "# TYPE hartii_kawpow_epoch gauge\nhartii_kawpow_epoch {}\n",
                "# TYPE hartii_kawpow_period gauge\nhartii_kawpow_period {}\n",
                "# TYPE hartii_kawpow_kernel_stalls_total counter\nhartii_kawpow_kernel_stalls_total {}\n",
                "# TYPE hartii_kawpow_uptime_seconds gauge\nhartii_kawpow_uptime_seconds {:.0}\n"
            ),
            s.hashrate, s.avg_hashrate, s.hashes, s.shares_found,
            self.accepted, self.rejected, self.dups_dropped, s.gpu_invalid,
            s.epoch, s.period, s.kernel_stalls, s.uptime_s
        )
    }
}

pub fn spawn(port: u16, state: Arc<Mutex<HttpState>>) -> Result<(), String> {
    let listener = TcpListener::bind(("127.0.0.1", port))
        .map_err(|e| format!("http status bind 127.0.0.1:{}: {}", port, e))?;
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let mut stream = match conn {
                Ok(s) => s,
                Err(_) => continue,
            };
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
            let mut buf = [0u8; 512];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = std::str::from_utf8(&buf[..n]).unwrap_or("");
            let first = req.lines().next().unwrap_or("");
            let (status, ctype, body) = if first.starts_with("GET /metrics ") {
                let body = state.lock().map(|g| g.to_prometheus()).unwrap_or_default();
                ("200 OK", "text/plain; version=0.0.4", body)
            } else if first.starts_with("GET /health ") {
                ("200 OK", "text/plain", "ok\n".into())
            } else if first.starts_with("GET /status ") || first.starts_with("GET /api/status ") || first.starts_with("GET / ") {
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn http_state_json_is_well_formed() {
        let st = HttpState {
            version: "0.3.0",
            pool: "127.0.0.1:3335".into(),
            accepted: 2,
            rejected: 0,
            dups_dropped: 0,
            subgroup_shuffle: true,
            status: Status {
                hashrate: 24_500_000.0,
                avg_hashrate: 24_100_000.0,
                hashes: 1_000_000,
                shares_found: 2,
                gpu_invalid: 0,
                dropped_results: 0,
                height: 4669902,
                period: 1556634,
                epoch: 622,
                batch: 65536,
                uptime_s: 30.0,
                kernel_stalls: 0,
            },
        };
        let j = st.to_json();
        assert!(j.contains("\"version\":\"0.3.0\""));
        assert!(j.contains("\"subgroup_shuffle\":true"));
        assert!(j.contains("\"hashrate_hs\":24500000"));
        assert!(j.contains("\"epoch\":622"));
        let p = st.to_prometheus();
        assert!(p.contains("hartii_kawpow_hashrate_hs 24500000"));
        assert!(p.contains("hartii_kawpow_shares_total{result=\"accepted\"} 2"));
    }
}
