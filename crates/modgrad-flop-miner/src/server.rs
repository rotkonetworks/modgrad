//! Drop-in HTTP/1.1 server matching FLOP's `miner-vllm-toploc` API contract.
//!
//! Endpoints (all guarded by constant-time `Authorization: Bearer <INFERENCE_API_KEY>`):
//! - `GET /health`
//! - `GET /v1/models`
//! - `POST /v1/chat/completions`

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use serde_json::{json, Value};

use crate::engine::{FlopInferenceEngine, InferError};

/// Constant-time byte comparison to prevent bearer-token timing leaks.
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub struct ServerHandle {
    pub addr: String,
    stop: Arc<AtomicBool>,
    join: Option<thread::JoinHandle<()>>,
}

impl ServerHandle {
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn spawn_server(
    bind_addr: &str,
    api_key: String,
    engine: Arc<FlopInferenceEngine>,
) -> Result<ServerHandle, String> {
    if api_key.trim().is_empty() {
        return Err("INFERENCE_API_KEY is required for HTTP serving".into());
    }
    let listener = TcpListener::bind(bind_addr).map_err(|e| format!("bind {bind_addr}: {e}"))?;
    let local = listener
        .local_addr()
        .map_err(|e| format!("local_addr: {e}"))?
        .to_string();
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking: {e}"))?;

    let stop = Arc::new(AtomicBool::new(false));
    let stop_c = stop.clone();
    let key = Arc::new(api_key);
    engine.metrics.push_log(format!("listening on http://{local}"));

    let join = thread::spawn(move || {
        while !stop_c.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _peer)) => {
                    let eng = engine.clone();
                    let k = key.clone();
                    thread::spawn(move || handle_conn(stream, &k, &eng));
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(25));
                }
                Err(_) => {
                    thread::sleep(Duration::from_millis(50));
                }
            }
        }
        engine.metrics.push_log("server stopped");
    });

    Ok(ServerHandle { addr: local, stop, join: Some(join) })
}

fn write_json(stream: &mut TcpStream, status: u16, reason: &str, body: &Value, extra_hdr: &str) {
    let payload = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra_hdr}Connection: close\r\n\r\n",
        payload.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.write_all(&payload);
    let _ = stream.flush();
}

fn handle_conn(mut stream: TcpStream, api_key: &str, engine: &FlopInferenceEngine) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));

    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("").split('?').next().unwrap_or("");

    let mut content_len = 0usize;
    let mut auth_hdr: Option<String> = None;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse::<usize>().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("authorization") {
                auth_hdr = Some(v.trim().to_string());
            }
        }
    }

    // Constant-time Bearer auth check matching service.py.
    let authed = auth_hdr
        .as_deref()
        .and_then(|h| h.split_once(' '))
        .is_some_and(|(scheme, tok)| {
            scheme.eq_ignore_ascii_case("bearer") && ct_eq(tok.as_bytes(), api_key.as_bytes())
        });
    if !authed {
        write_json(
            &mut stream,
            401,
            "Unauthorized",
            &json!({ "detail": "Invalid inference bearer token" }),
            "WWW-Authenticate: Bearer\r\n",
        );
        return;
    }

    match (method, path) {
        ("GET", "/health") => {
            write_json(&mut stream, 200, "OK", &engine.health_json(), "");
        }
        ("GET", "/v1/models") => {
            write_json(
                &mut stream,
                200,
                "OK",
                &json!({
                    "object": "list",
                    "data": [{
                        "id": engine.model_name,
                        "object": "model",
                        "owned_by": "modgrad",
                        "model_hash": engine.model_hash,
                    }]
                }),
                "",
            );
        }
        ("POST", "/v1/chat/completions") => {
            if content_len > 16 * 1024 * 1024 {
                write_json(&mut stream, 413, "Payload Too Large", &json!({ "detail": "body too large" }), "");
                return;
            }
            let mut body_bytes = vec![0u8; content_len];
            if reader.read_exact(&mut body_bytes).is_err() {
                write_json(&mut stream, 400, "Bad Request", &json!({ "detail": "incomplete body" }), "");
                return;
            }
            let body: Value = match serde_json::from_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => {
                    write_json(&mut stream, 400, "Bad Request", &json!({ "detail": format!("invalid json: {e}") }), "");
                    return;
                }
            };
            match engine.chat_completions(&body) {
                Ok(resp) => write_json(&mut stream, 200, "OK", &resp, ""),
                Err(InferError::BadRequest(msg)) => {
                    engine.metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
                    write_json(&mut stream, 400, "Bad Request", &json!({ "detail": msg }), "");
                }
                Err(InferError::Internal(msg)) => {
                    engine.metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
                    write_json(&mut stream, 500, "Internal Server Error", &json!({ "detail": msg }), "");
                }
            }
        }
        _ => {
            write_json(&mut stream, 404, "Not Found", &json!({ "detail": "not found" }), "");
        }
    }
}
