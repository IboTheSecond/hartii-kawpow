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
    pub status: Status,
}

impl HttpState {
    pub fn to_json(&self) -> String {
        let s = &self.status;
        format!(
            concat!(
                "{{\"version\":{},\"engine\":\"rust-vulkan-kawpow\",\"pool\":{},",
                "\"hashrate_hs\":{:.0},\"avg_hashrate_hs\":{:.0},\"hashes\":{},",
                "\"shares_found\":{},\"gpu_invalid\":{},\"dropped_results\":{},",
                "\"height\":{},\"period\":{},\"epoch\":{},\"batch\":{},",
                "\"uptime_s\":{:.0},\"kernel_stalls\":{}}}\n"
            ),
            escape(self.version),
            escape(&self.pool),
            s.hashrate,
            s.avg_hashrate,
            s.hashes,
            s.shares_found,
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
            let ok_path = first.starts_with("GET /status ")
                || first.starts_with("GET /api/status ")
                || first.starts_with("GET / ");
            let (status, body) = if ok_path {
                let body = state.lock().map(|g| g.to_json()).unwrap_or_else(|_| "{}\n".into());
                ("200 OK", body)
            } else {
                ("404 Not Found", "{\"error\":\"not found\"}\n".into())
            };
            let resp = format!(
                "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                status,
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
            version: "0.2.0",
            pool: "127.0.0.1:3335".into(),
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
        assert!(j.contains("\"version\":\"0.2.0\""));
        assert!(j.contains("\"engine\":\"rust-vulkan-kawpow\""));
        assert!(j.contains("\"hashrate_hs\":24500000"));
        assert!(j.contains("\"epoch\":622"));
    }
}
