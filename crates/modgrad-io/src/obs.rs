//! Zero-dependency pure-Rust client for streaming metrics, 1D/N-D tensors,
//! events, and run summaries directly to `modgrad-obs` over HTTP/1.1.
//!
//! Uses only `std::net::TcpStream` and `serde_json` (no Python scrapers, no
//! async runtime, non-fatal on transient network errors so training never stops).

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use serde_json::{json, Map, Value};

/// One step row containing scalar metrics and optional tensor payloads.
#[derive(Debug, Clone)]
pub struct ObsRow {
    map: Map<String, Value>,
}

impl ObsRow {
    /// Start a new observation row at `step`.
    pub fn new(step: u64) -> Self {
        let mut map = Map::new();
        map.insert("step".to_string(), json!(step));
        Self { map }
    }

    /// Add a finite `f32` scalar metric (non-finite values are silently omitted
    /// so serialized JSON is always valid).
    pub fn metric(mut self, key: &str, value: f32) -> Self {
        if value.is_finite() {
            self.map.insert(key.to_string(), json!(value));
        }
        self
    }

    /// Add a finite `f64` scalar metric (non-finite values are silently omitted).
    pub fn metric_f64(mut self, key: &str, value: f64) -> Self {
        if value.is_finite() {
            self.map.insert(key.to_string(), json!(value));
        }
        self
    }

    /// Add an unsigned integer scalar metric.
    pub fn metric_u64(mut self, key: &str, value: u64) -> Self {
        self.map.insert(key.to_string(), json!(value));
        self
    }

    /// Add a 1D tensor payload (ideal for `modgrad-obs` 3D ridge distributions).
    /// Non-finite entries are sanitized to `0.0`.
    pub fn tensor1d(self, key: &str, data: &[f32]) -> Self {
        self.tensor(key, &[data.len()], data)
    }

    /// Add an N-D tensor payload (`{ "tensor": { "shape": [...], "data": [...] } }`).
    /// Non-finite entries are sanitized to `0.0`.
    pub fn tensor(mut self, key: &str, shape: &[usize], data: &[f32]) -> Self {
        let clean: Vec<f32> = data
            .iter()
            .map(|&v| if v.is_finite() { v } else { 0.0 })
            .collect();
        self.map.insert(
            key.to_string(),
            json!({
                "tensor": {
                    "shape": shape,
                    "data": clean,
                }
            }),
        );
        self
    }

    /// Consume this row into a JSON object value.
    pub fn into_value(self) -> Value {
        Value::Object(self.map)
    }
}

/// Compute a normalized `bins`-wide histogram density over `[lo, hi]` for
/// `tensor1d` streaming into `modgrad-obs` 3D ridge views.
pub fn histogram_density(values: &[f32], bins: usize, lo: f32, hi: f32) -> Vec<f32> {
    if bins == 0 {
        return Vec::new();
    }
    let mut counts = vec![0.0f32; bins];
    if values.is_empty() || !(hi > lo) {
        return counts;
    }
    let span = hi - lo;
    let mut total = 0.0f32;
    for &v in values {
        if !v.is_finite() {
            continue;
        }
        let u = ((v - lo) / span).clamp(0.0, 0.999_999);
        let idx = (u * bins as f32) as usize;
        counts[idx.min(bins - 1)] += 1.0;
        total += 1.0;
    }
    if total > 0.0 {
        let inv = 1.0 / total;
        for c in &mut counts {
            *c *= inv;
        }
    }
    counts
}

/// Pure-Rust HTTP/1.1 client for `modgrad-obs` (`POST /api/v1/runs/{run_id}/log`).
#[derive(Debug, Clone)]
pub struct ObsClient {
    base_url: String,
    run_id: String,
    token: Option<String>,
    connect_timeout_ms: u64,
    write_timeout_ms: u64,
}

impl ObsClient {
    /// Create a client targeting `base_url` (e.g. `"http://127.0.0.1:8790"`) and
    /// `run_id` (e.g. `"warlok/v4_episodic"`).
    pub fn new(base_url: impl Into<String>, run_id: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            run_id: run_id.into().trim_matches('/').to_string(),
            token: None,
            connect_timeout_ms: 500,
            write_timeout_ms: 1000,
        }
    }

    /// Build a client from `MODGRAD_URL` (or fallback `MODGRAD_OBS_URL`), and optional
    /// `MODGRAD_TOKEN` (or fallback `MODGRAD_OBS_TOKEN`).
    /// Returns `None` when neither URL env var is set or non-empty.
    pub fn from_env(run_id: impl Into<String>) -> Option<Self> {
        let url = std::env::var("MODGRAD_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                std::env::var("MODGRAD_OBS_URL")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })?;
        let mut client = Self::new(url.trim(), run_id);
        let tok = std::env::var("MODGRAD_TOKEN")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                std::env::var("MODGRAD_OBS_TOKEN")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            });
        if let Some(tok) = tok {
            client.token = Some(tok.trim().to_string());
        }
        Some(client)
    }

    /// Attach a bearer token for authenticated `modgrad-obs` deployments.
    pub fn with_token(mut self, token: impl Into<String>) -> Self {
        let t = token.into();
        self.token = if t.trim().is_empty() { None } else { Some(t) };
        self
    }

    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    /// POST an arbitrary JSON body to `/api/v1/runs/{run_id}/log`.
    /// Supports both `http://` (zero-overhead `TcpStream`) and `https://` (pure-Rust `ureq`).
    /// Non-fatal on network or serialization errors; returns `true` on 2xx response.
    pub fn post_raw(&self, body: &Value) -> bool {
        let Ok(payload) = serde_json::to_vec(body) else {
            return false;
        };

        if self.base_url.starts_with("https://") {
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            {
                let url = format!("{}/api/v1/runs/{}/log", self.base_url, self.run_id);
                let cfg = ureq::config::Config::builder()
                    .timeout_global(Some(Duration::from_secs(10)))
                    .http_status_as_error(false)
                    .build();
                let agent = ureq::Agent::new_with_config(cfg);
                let mut req = agent.post(&url).header("Content-Type", "application/json");
                if let Some(tok) = &self.token {
                    req = req.header("Authorization", &format!("Bearer {tok}"));
                }
                return match req.send(&payload[..]) {
                    Ok(resp) => (200..300).contains(&resp.status().as_u16()),
                    Err(_) => false,
                };
            }
            #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
            {
                return false;
            }
        }

        let host_port = self
            .base_url
            .strip_prefix("http://")
            .unwrap_or(&self.base_url)
            .split('/')
            .next()
            .unwrap_or("127.0.0.1:8790");
        let addr = if host_port.contains(':') {
            host_port.to_string()
        } else {
            format!("{host_port}:80")
        };
        let Ok(addrs) = addr.as_str().to_socket_addrs() else {
            return false;
        };
        let Some(sock) = addrs.into_iter().next() else {
            return false;
        };
        let Ok(mut stream) =
            TcpStream::connect_timeout(&sock, Duration::from_millis(self.connect_timeout_ms))
        else {
            return false;
        };
        let _ = stream.set_write_timeout(Some(Duration::from_millis(self.write_timeout_ms)));
        let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));

        let auth_hdr = match &self.token {
            Some(tok) => format!("Authorization: Bearer {tok}\r\n"),
            None => String::new(),
        };
        let req = format!(
            "POST /api/v1/runs/{}/log HTTP/1.1\r\nHost: {host_port}\r\n{auth_hdr}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.run_id,
            payload.len()
        );
        if stream.write_all(req.as_bytes()).is_err() {
            return false;
        }
        if stream.write_all(&payload).is_err() {
            return false;
        }
        if stream.flush().is_err() {
            return false;
        }
        let mut resp = [0u8; 256];
        let n = stream.read(&mut resp).unwrap_or(0);
        if n == 0 {
            return false;
        }
        let first_line = std::str::from_utf8(&resp[..n])
            .unwrap_or("")
            .lines()
            .next()
            .unwrap_or("");
        // Accept any 2xx HTTP/1.x status line (e.g. "HTTP/1.1 200 OK")
        first_line
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse::<u16>().ok())
            .is_some_and(|code| (200..300).contains(&code))
    }

    /// Log run configuration metadata.
    pub fn log_config(&self, config: Value) -> bool {
        self.post_raw(&json!({ "config": config }))
    }

    /// Log a single observation row.
    pub fn log_row(&self, row: ObsRow) -> bool {
        self.post_raw(&json!({ "rows": [row.into_value()] }))
    }

    /// Log a single observation row alongside milestone event strings.
    pub fn log_row_with_events(&self, row: ObsRow, events: &[&str]) -> bool {
        self.post_raw(&json!({
            "rows": [row.into_value()],
            "events": events,
        }))
    }

    /// Mark the run finished with a final summary object.
    pub fn finish(&self, summary: Value) -> bool {
        self.post_raw(&json!({
            "summary": summary,
            "finish": true,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::net::TcpListener;
    use std::thread;

    fn read_one_http_request(stream: &mut TcpStream) -> (String, String) {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end;
        loop {
            let n = stream.read(&mut chunk).unwrap_or(0);
            if n == 0 {
                header_end = buf.len();
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = pos;
                break;
            }
        }
        let header = String::from_utf8_lossy(&buf[..header_end]).into_owned();
        let content_len = header
            .lines()
            .find_map(|line| {
                let (k, v) = line.split_once(':')?;
                if k.eq_ignore_ascii_case("content-length") {
                    v.trim().parse::<usize>().ok()
                } else {
                    None
                }
            })
            .unwrap_or(0);
        let body_start = (header_end + 4).min(buf.len());
        while buf.len() - body_start < content_len {
            let n = stream.read(&mut chunk).unwrap_or(0);
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
        }
        let body = String::from_utf8_lossy(&buf[body_start..body_start + content_len.min(buf.len() - body_start)]).into_owned();
        let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok");
        (header, body)
    }

    #[test]
    fn obs_row_drops_non_finite_metrics() {
        let v = ObsRow::new(7)
            .metric("loss", 0.25)
            .metric("bad_nan", f32::NAN)
            .metric("bad_inf", f32::INFINITY)
            .metric_f64("bad_ninf", f64::NEG_INFINITY)
            .metric_u64("chunks", 128)
            .tensor1d("dist", &[0.5, f32::NAN, 0.5])
            .into_value();
        let obj = v.as_object().unwrap();
        assert_eq!(obj.get("step").unwrap(), 7);
        assert!(obj.contains_key("loss"));
        assert!(obj.contains_key("chunks"));
        assert!(!obj.contains_key("bad_nan"));
        assert!(!obj.contains_key("bad_inf"));
        assert!(!obj.contains_key("bad_ninf"));
        let dist = obj["dist"]["tensor"]["data"].as_array().unwrap();
        assert_eq!(dist.len(), 3);
        assert_eq!(dist[1].as_f64().unwrap(), 0.0);
    }

    #[test]
    fn obs_client_posts_metrics_tensors_and_finish_to_local_listener() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let mut received = Vec::new();
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                received.push(read_one_http_request(&mut stream));
            }
            received
        });

        let client = ObsClient::new(format!("http://{addr}"), "proj/run1").with_token("secret");
        assert!(client.log_config(json!({ "d": 160 })));
        let hist = histogram_density(&[-1.5, -0.5, 0.5, 1.5], 4, -2.0, 2.0);
        assert!(client.log_row_with_events(
            ObsRow::new(12)
                .metric("jepa_r2", 0.42)
                .tensor1d("return_dist", &hist),
            &["PROMOTED gen01"],
        ));
        assert!(client.finish(json!({ "elo": 2610 })));

        let reqs = handle.join().unwrap();
        for (hdr, _) in &reqs {
            assert!(hdr.starts_with("POST /api/v1/runs/proj/run1/log HTTP/1.1"), "bad path: {hdr}");
            assert!(hdr.contains("Authorization: Bearer secret"), "missing bearer header: {hdr}");
        }

        let cfg: Value = serde_json::from_str(&reqs[0].1).unwrap();
        assert_eq!(cfg["config"]["d"], 160);

        let row_msg: Value = serde_json::from_str(&reqs[1].1).unwrap();
        assert_eq!(row_msg["rows"][0]["step"], 12);
        assert_eq!(row_msg["events"][0], "PROMOTED gen01");
        assert_eq!(row_msg["rows"][0]["return_dist"]["tensor"]["shape"], json!([4]));
        let data = row_msg["rows"][0]["return_dist"]["tensor"]["data"].as_array().unwrap();
        assert_eq!(data.len(), 4);
        for d in data {
            assert!((d.as_f64().unwrap() - 0.25).abs() < 1e-6);
        }

        let fin: Value = serde_json::from_str(&reqs[2].1).unwrap();
        assert_eq!(fin["finish"], true);
        assert_eq!(fin["summary"]["elo"], 2610);
    }

    #[test]
    fn obs_client_returns_false_on_non_2xx() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(
                b"HTTP/1.1 400 Bad Request\r\nContent-Length: 3\r\nConnection: close\r\n\r\nbad",
            );
            let _ = stream.flush();
        });

        let client = ObsClient::new(format!("http://{addr}"), "proj/run_err");
        assert!(!client.log_row(ObsRow::new(1).metric("x", 1.0)));
        handle.join().unwrap();
    }
}
