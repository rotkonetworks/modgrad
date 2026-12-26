//! Native NiceHash-grade desktop GUI for `modgrad-flop-miner` (`--features gui`, `egui` / `eframe`).
//!
//! Three clean dark-obsidian tabs:
//! - **Mine**: One-click Start/Stop hero button, GPU badge, auto-recommended model, KPI cards, TOPLOC chart, logs.
//! - **Wallet**: Built-in Polkadot/Substrate (`sr25519`, SS58 prefix 42) wallet with create/import,
//!   QR-code receiving, live on-chain balance, hidden-by-default backup phrase, and signed `Balances::transfer_*`.
//! - **Models & Setup**: Live `releases.json` catalog, background download, MODEL_HASH verify,
//!   `miner-worker` bundle generator (auto-exports `signer`), and `app.modgrad.com` telemetry config.

use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::thread;

use eframe::egui;
use modgrad_flop_miner::chain::{
    fetch_account_balance, send_flop, AccountBalance, FlopNetwork, TransferMode, TransferReceipt,
};
use modgrad_flop_miner::engine::{EngineConfig, FlopInferenceEngine, MinerMetrics};
use modgrad_flop_miner::modelpack::pack_dir;
use modgrad_flop_miner::registry::{
    detect_gpus, fetch_model_snapshot, fetch_releases, recommend_model, write_signer_into_bundle,
    write_worker_bundle, DetectedGpu, FlopModelEntry, FlopReleaseManifest, DEFAULT_RELEASES_URL,
};
use modgrad_flop_miner::server::{spawn_server, ServerHandle};
use modgrad_flop_miner::wallet::{
    default_wallet_path, format_planck_to_flop, parse_flop_to_planck, qr_matrix, short_ss58,
    validate_ss58, FlopWallet,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Mine,
    Wallet,
    Models,
}

struct MinerGui {
    tab: Tab,
    network: FlopNetwork,
    gpus: Vec<DetectedGpu>,
    manifest: Arc<Mutex<Option<Result<FlopReleaseManifest, String>>>>,
    auto_selected: bool,
    selected_idx: Option<usize>,
    only_fitting: bool,

    // Mining server settings
    model_dir: String,
    bind_addr: String,
    api_key: String,
    public_host: String,
    bundle_dir: String,
    mock_reference: bool,
    obs_url: String,
    obs_token: String,
    obs_run: String,
    status_msg: String,
    metrics: Arc<MinerMetrics>,
    server: Option<ServerHandle>,

    // Background download status
    download_state: Arc<Mutex<Option<String>>>,

    // Wallet state
    wallet_path: PathBuf,
    wallet: Option<FlopWallet>,
    import_suri: String,
    reveal_mnemonic: bool,
    balance_state: Arc<Mutex<Option<Result<AccountBalance, String>>>>,
    balance_loading: Arc<Mutex<bool>>,
    send_to: String,
    send_amount: String,
    send_mode: TransferMode,
    send_state: Arc<Mutex<Option<Result<TransferReceipt, String>>>>,
    send_loading: Arc<Mutex<bool>>,
    cached_qr: Option<(String, usize, Vec<bool>)>,
}

impl MinerGui {
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let gpus = detect_gpus();
        let manifest = Arc::new(Mutex::new(None));
        let m_clone = manifest.clone();
        thread::spawn(move || {
            *m_clone.lock().unwrap() = Some(fetch_releases(DEFAULT_RELEASES_URL));
        });

        let wallet_path = default_wallet_path();
        let wallet = if wallet_path.is_file() {
            FlopWallet::load(&wallet_path).ok()
        } else {
            None
        };

        let cached_qr = wallet.as_ref().and_then(|w| {
            qr_matrix(&w.ss58).ok().map(|(sz, px)| (w.ss58.clone(), sz, px))
        });

        let status_msg = if wallet.is_some() {
            "Ready — wallet loaded. Fetching releases.json...".into()
        } else {
            "Ready — create or import a wallet in the Wallet tab. Fetching releases.json...".into()
        };

        let gui = Self {
            tab: Tab::Mine,
            network: FlopNetwork::Testnet,
            gpus,
            manifest,
            auto_selected: false,
            selected_idx: None,
            only_fitting: true,
            model_dir: "/steam/llm/qwen2.5-0.5b".into(),
            bind_addr: "127.0.0.1:8000".into(),
            api_key: "modgrad-local-dev-key".into(),
            public_host: "miner.example.com".into(),
            bundle_dir: "/tmp/flop-worker-bundle".into(),
            mock_reference: true,
            obs_url: "https://app.modgrad.com".into(),
            obs_token: String::new(),
            obs_run: "flop/miner".into(),
            status_msg,
            metrics: MinerMetrics::new(),
            server: None,
            download_state: Arc::new(Mutex::new(None)),
            wallet_path,
            wallet,
            import_suri: String::new(),
            reveal_mnemonic: false,
            balance_state: Arc::new(Mutex::new(None)),
            balance_loading: Arc::new(Mutex::new(false)),
            send_to: String::new(),
            send_amount: String::new(),
            send_mode: TransferMode::KeepAlive,
            send_state: Arc::new(Mutex::new(None)),
            send_loading: Arc::new(Mutex::new(false)),
            cached_qr,
        };
        gui.refresh_balance();
        gui
    }

    fn max_vram_mb(&self) -> u64 {
        self.gpus.iter().map(|g| g.vram_mb).max().unwrap_or(0)
    }

    fn maybe_auto_select_model(&mut self) {
        if self.auto_selected {
            return;
        }
        let guard = self.manifest.lock().unwrap();
        if let Some(Ok(man)) = guard.as_ref() {
            if let Some(rec) = recommend_model(man, &self.gpus) {
                if let Some(idx) = man.models.iter().position(|e| e.hash == rec.hash) {
                    self.selected_idx = Some(idx);
                    self.status_msg = format!("Auto-selected {} for your hardware", rec.name);
                }
            }
            self.auto_selected = true;
        }
    }

    fn selected_entry(&self) -> Option<FlopModelEntry> {
        let idx = self.selected_idx?;
        let guard = self.manifest.lock().unwrap();
        guard.as_ref()?.as_ref().ok()?.models.get(idx).cloned()
    }

    fn set_wallet(&mut self, w: FlopWallet) {
        self.cached_qr = qr_matrix(&w.ss58).ok().map(|(sz, px)| (w.ss58.clone(), sz, px));
        self.reveal_mnemonic = false;
        self.wallet = Some(w);
        *self.balance_state.lock().unwrap() = None;
        self.refresh_balance();
    }

    fn refresh_balance(&self) {
        let Some(ref w) = self.wallet else {
            return;
        };
        if *self.balance_loading.lock().unwrap() {
            return;
        }
        *self.balance_loading.lock().unwrap() = true;
        let rpc = self.network.http_rpc().to_string();
        let ss58 = w.ss58.clone();
        let state = self.balance_state.clone();
        let loading = self.balance_loading.clone();
        thread::spawn(move || {
            let res = fetch_account_balance(&rpc, &ss58);
            *state.lock().unwrap() = Some(res);
            *loading.lock().unwrap() = false;
        });
    }

    fn start_send(&mut self) {
        let Some(w) = self.wallet.clone() else {
            return;
        };
        if *self.send_loading.lock().unwrap() {
            return;
        }
        if !validate_ss58(&self.send_to) {
            *self.send_state.lock().unwrap() = Some(Err("Invalid recipient SS58 address".into()));
            return;
        }
        let amount_planck = if matches!(self.send_mode, TransferMode::All) {
            0
        } else {
            match parse_flop_to_planck(&self.send_amount) {
                Ok(v) if v > 0 => v,
                Ok(_) => {
                    *self.send_state.lock().unwrap() =
                        Some(Err("Amount must be greater than zero".into()));
                    return;
                }
                Err(e) => {
                    *self.send_state.lock().unwrap() = Some(Err(e));
                    return;
                }
            }
        };

        *self.send_loading.lock().unwrap() = true;
        *self.send_state.lock().unwrap() = None;
        let rpc = self.network.http_rpc().to_string();
        let dest = self.send_to.trim().to_string();
        let mode = self.send_mode;
        let send_state = self.send_state.clone();
        let send_loading = self.send_loading.clone();
        let bal_state = self.balance_state.clone();
        let ss58_self = w.ss58.clone();
        thread::spawn(move || {
            let res = send_flop(&rpc, &w, &dest, amount_planck, mode);
            let ok = res.is_ok();
            *send_state.lock().unwrap() = Some(res);
            if ok {
                if let Ok(bal) = fetch_account_balance(&rpc, &ss58_self) {
                    *bal_state.lock().unwrap() = Some(Ok(bal));
                }
            }
            *send_loading.lock().unwrap() = false;
        });
    }

    fn start_server(&mut self) {
        if self.server.is_some() {
            return;
        }
        let sel = self.selected_entry();
        let cfg = EngineConfig {
            model_name: sel
                .as_ref()
                .map(|e| e.name.clone())
                .unwrap_or_else(|| "Qwen/Qwen2.5-0.5B-Instruct".into()),
            model_dir: if self.mock_reference {
                None
            } else {
                Some(self.model_dir.clone())
            },
            model_hash: sel.as_ref().map(|e| e.hash.clone()),
            precision: "bf16".into(),
            decode_policy_json: sel.as_ref().and_then(|e| e.decode_policy_json.clone()),
            decode_policy_hash: sel.as_ref().and_then(|e| e.decode_policy_hash.clone()),
            max_model_len: 8192,
            max_new_tokens: 512,
            mock_reference: self.mock_reference,
            obs_url: (!self.obs_url.trim().is_empty()).then(|| self.obs_url.clone()),
            obs_token: (!self.obs_token.trim().is_empty()).then(|| self.obs_token.clone()),
            obs_run: (!self.obs_run.trim().is_empty()).then(|| self.obs_run.clone()),
        };
        match FlopInferenceEngine::load(cfg, self.metrics.clone()) {
            Ok(eng) => match spawn_server(&self.bind_addr, self.api_key.clone(), Arc::new(eng)) {
                Ok(h) => {
                    self.status_msg = format!("Mining server LIVE on http://{}", h.addr);
                    self.server = Some(h);
                }
                Err(e) => self.status_msg = format!("Bind error: {e}"),
            },
            Err(e) => self.status_msg = format!("Load error: {e}"),
        }
    }

    fn stop_server(&mut self) {
        if let Some(mut s) = self.server.take() {
            s.stop();
            self.status_msg = "Mining stopped".into();
        }
    }

    fn current_balance(&self) -> Option<AccountBalance> {
        self.balance_state
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|r| r.as_ref().ok())
            .cloned()
    }

    fn draw_kpi_card(ui: &mut egui::Ui, label: &str, value: &str, accent: egui::Color32) {
        egui::Frame::new()
            .fill(egui::Color32::from_rgb(20, 24, 34))
            .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(40, 48, 66)))
            .corner_radius(8.0)
            .inner_margin(egui::Margin::symmetric(14, 10))
            .show(ui, |ui| {
                ui.set_min_width(130.0);
                ui.label(egui::RichText::new(label).small().color(egui::Color32::from_rgb(156, 163, 175)));
                ui.add_space(2.0);
                ui.label(egui::RichText::new(value).size(20.0).strong().color(accent));
            });
    }

    fn draw_qr(ui: &mut egui::Ui, width: usize, pixels: &[bool], module_px: f32) {
        let quiet = 2usize;
        let total_cells = width + quiet * 2;
        let side = total_cells as f32 * module_px;
        let (rect, _) = ui.allocate_exact_size(egui::vec2(side, side), egui::Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 6.0, egui::Color32::WHITE);
        for y in 0..width {
            for x in 0..width {
                if pixels[y * width + x] {
                    let rx = rect.left() + (x + quiet) as f32 * module_px;
                    let ry = rect.top() + (y + quiet) as f32 * module_px;
                    painter.rect_filled(
                        egui::Rect::from_min_size(
                            egui::pos2(rx, ry),
                            egui::vec2(module_px, module_px),
                        ),
                        0.0,
                        egui::Color32::BLACK,
                    );
                }
            }
        }
    }

    fn ui_mine_tab(&mut self, ui: &mut egui::Ui) {
        // Hero card: Hardware + Model Picker + Giant Start/Stop Button
        egui::Frame::new()
            .fill(egui::Color32::from_rgb(18, 22, 31))
            .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(38, 46, 62)))
            .corner_radius(10.0)
            .inner_margin(egui::Margin::same(16))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(egui::RichText::new("FLOP Compute Node").strong().size(18.0));
                        if self.gpus.is_empty() {
                            ui.colored_label(
                                egui::Color32::from_rgb(250, 204, 21),
                                "CPU fallback mode (no discrete GPU detected)",
                            );
                        } else {
                            for g in &self.gpus {
                                ui.colored_label(
                                    egui::Color32::from_rgb(74, 222, 128),
                                    format!(
                                        "{} {} · {:.1} GiB{}",
                                        g.vendor,
                                        g.name,
                                        g.vram_mb as f64 / 1024.0,
                                        g.arch
                                            .as_deref()
                                            .map(|a| format!(" · {a}"))
                                            .unwrap_or_default()
                                    ),
                                );
                            }
                        }
                        ui.add_space(6.0);

                        // Model dropdown
                        let current_label = self
                            .selected_entry()
                            .map(|e| format!("{} ({:.1}G · {})", e.name, e.est_vram_gb, e.arch))
                            .unwrap_or_else(|| "Select model...".into());
                        let guard_models = self
                            .manifest
                            .lock()
                            .unwrap()
                            .as_ref()
                            .and_then(|r| r.as_ref().ok())
                            .map(|m| m.models.clone());
                        egui::ComboBox::from_id_salt("mine_model_combo")
                            .width(420.0)
                            .selected_text(current_label)
                            .show_ui(ui, |ui| {
                                if let Some(models) = guard_models {
                                    for (i, e) in models.iter().enumerate() {
                                        let badge = if e.phase == 1 { "P1" } else { "P2" };
                                        let text = format!(
                                            "[{badge}] {} ({:.1}G · {})",
                                            e.name, e.est_vram_gb, e.arch
                                        );
                                        if ui.selectable_label(self.selected_idx == Some(i), text).clicked() {
                                            self.selected_idx = Some(i);
                                        }
                                    }
                                } else {
                                    ui.label("Loading releases.json...");
                                }
                            });
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut self.mock_reference, "Mock reference (no weights needed)");
                            if !self.mock_reference {
                                ui.label("Checkpoint:");
                                ui.add(egui::TextEdit::singleline(&mut self.model_dir).desired_width(240.0));
                            }
                        });
                    });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let running = self.server.is_some();
                        let (btn_text, btn_fill) = if running {
                            ("■  STOP MINING", egui::Color32::from_rgb(185, 28, 28))
                        } else {
                            ("▶  START MINING", egui::Color32::from_rgb(22, 163, 74))
                        };
                        let btn = egui::Button::new(
                            egui::RichText::new(btn_text).size(16.0).strong().color(egui::Color32::WHITE),
                        )
                        .fill(btn_fill)
                        .corner_radius(8.0)
                        .min_size(egui::vec2(190.0, 58.0));
                        if ui.add(btn).clicked() {
                            if running {
                                self.stop_server();
                            } else {
                                self.start_server();
                            }
                        }
                    });
                });
            });

        ui.add_space(12.0);
        let snap = self.metrics.snapshot();
        let reqs = self.metrics.requests_served.load(Ordering::Relaxed);
        let proofs = self.metrics.toploc_captures.load(Ordering::Relaxed);
        let bal_str = self
            .current_balance()
            .map(|b| format!("{} FLOP", b.free_flop()))
            .unwrap_or_else(|| if self.wallet.is_some() { "...".into() } else { "No wallet".into() });

        ui.horizontal_wrapped(|ui| {
            Self::draw_kpi_card(ui, "REQUESTS", &reqs.to_string(), egui::Color32::from_rgb(226, 232, 240));
            Self::draw_kpi_card(ui, "TOPLOC PROOFS", &proofs.to_string(), egui::Color32::from_rgb(56, 189, 248));
            Self::draw_kpi_card(ui, "SPEED", &format!("{:.1} tok/s", snap.last_tok_per_s), egui::Color32::from_rgb(74, 222, 128));
            Self::draw_kpi_card(ui, "LATENCY (TTFT)", &format!("{:.0} ms", snap.last_ttft_ms), egui::Color32::from_rgb(251, 191, 36));
            Self::draw_kpi_card(ui, "WALLET BALANCE", &bal_str, egui::Color32::from_rgb(167, 139, 250));
        });

        if !snap.last_lanes.is_empty() {
            ui.add_space(12.0);
            ui.label(
                egui::RichText::new(format!("Latest TOPLOC Lanes ({})", snap.last_producer))
                    .strong(),
            );
            let (rect, _) = ui.allocate_exact_size(
                egui::vec2(ui.available_width(), 76.0),
                egui::Sense::hover(),
            );
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 6.0, egui::Color32::from_rgb(20, 24, 34));
            let max_abs = snap
                .last_lanes
                .iter()
                .map(|v| (*v as f32).abs())
                .fold(1.0f32, f32::max);
            let bw = rect.width() / snap.last_lanes.len().max(1) as f32;
            let mid_y = rect.center().y;
            for (i, &val) in snap.last_lanes.iter().enumerate() {
                let frac = (val as f32 / max_abs).clamp(-1.0, 1.0);
                let h = frac * (rect.height() * 0.42);
                let x0 = rect.left() + i as f32 * bw + 3.0;
                let x1 = x0 + (bw - 6.0).max(2.0);
                let r = egui::Rect::from_min_max(
                    egui::pos2(x0, mid_y.min(mid_y - h)),
                    egui::pos2(x1, mid_y.max(mid_y - h)),
                );
                let col = if val >= 0 {
                    egui::Color32::from_rgb(56, 189, 248)
                } else {
                    egui::Color32::from_rgb(251, 146, 60)
                };
                painter.rect_filled(r, 2.0, col);
            }
        }

        ui.add_space(12.0);
        ui.strong("Live Event Log");
        egui::Frame::new()
            .fill(egui::Color32::from_rgb(10, 12, 16))
            .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(34, 40, 54)))
            .corner_radius(6.0)
            .inner_margin(egui::Margin::same(8))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .stick_to_bottom(true)
                    .max_height(240.0)
                    .show(ui, |ui| {
                        if snap.logs.is_empty() {
                            ui.monospace("Waiting for inference requests...");
                        } else {
                            for line in &snap.logs {
                                ui.monospace(line);
                            }
                        }
                    });
            });
    }

    fn ui_wallet_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        if self.wallet.is_none() {
            ui.columns(2, |cols| {
                // Create card
                egui::Frame::new()
                    .fill(egui::Color32::from_rgb(18, 22, 31))
                    .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(38, 46, 62)))
                    .corner_radius(10.0)
                    .inner_margin(egui::Margin::same(18))
                    .show(&mut cols[0], |ui| {
                        ui.heading("Create New Wallet");
                        ui.label("Generates a fresh Polkadot/Substrate sr25519 keypair (12 BIP39 words, SS58 prefix 42). Saved locally with mode 0600.");
                        ui.add_space(10.0);
                        ui.label(egui::RichText::new(format!("Path: {}", self.wallet_path.display())).small().weak());
                        ui.add_space(12.0);
                        let btn = egui::Button::new(
                            egui::RichText::new("Create 12-Word Wallet").strong().color(egui::Color32::WHITE),
                        )
                        .fill(egui::Color32::from_rgb(22, 163, 74))
                        .min_size(egui::vec2(200.0, 38.0));
                        if ui.add(btn).clicked() {
                            match FlopWallet::generate(12, "miner") {
                                Ok(w) => match w.save(&self.wallet_path) {
                                    Ok(()) => {
                                        self.status_msg = format!("Created wallet {}", short_ss58(&w.ss58));
                                        self.set_wallet(w);
                                    }
                                    Err(e) => self.status_msg = format!("Save wallet failed: {e}"),
                                },
                                Err(e) => self.status_msg = format!("Generate wallet failed: {e}"),
                            }
                        }
                    });

                // Import card
                egui::Frame::new()
                    .fill(egui::Color32::from_rgb(18, 22, 31))
                    .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(38, 46, 62)))
                    .corner_radius(10.0)
                    .inner_margin(egui::Margin::same(18))
                    .show(&mut cols[1], |ui| {
                        ui.heading("Import Existing Wallet");
                        ui.label("Paste a 12/24-word BIP39 mnemonic, a 0x 32-byte hex seed (MINER_SIGNER_FILE), or a dev URI (//Alice).");
                        ui.add_space(10.0);
                        ui.add(
                            egui::TextEdit::singleline(&mut self.import_suri)
                                .password(true)
                                .hint_text("Mnemonic, 0x seed, or //Alice")
                                .desired_width(f32::INFINITY),
                        );
                        ui.add_space(12.0);
                        if ui.button("Import & Save (0600)").clicked() {
                            match FlopWallet::from_suri(&self.import_suri, "miner") {
                                Ok(w) => match w.save(&self.wallet_path) {
                                    Ok(()) => {
                                        self.import_suri.clear();
                                        self.status_msg = format!("Imported wallet {}", short_ss58(&w.ss58));
                                        self.set_wallet(w);
                                    }
                                    Err(e) => self.status_msg = format!("Save wallet failed: {e}"),
                                },
                                Err(e) => self.status_msg = format!("Import failed: {e}"),
                            }
                        }
                    });
            });
            return;
        }

        let wallet = self.wallet.clone().unwrap();
        let bal_guard = self.balance_state.lock().unwrap().clone();
        let bal_loading = *self.balance_loading.lock().unwrap();

        ui.columns(2, |cols| {
            // Left: Receive FLOP + Balance + Backup
            egui::Frame::new()
                .fill(egui::Color32::from_rgb(18, 22, 31))
                .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(38, 46, 62)))
                .corner_radius(10.0)
                .inner_margin(egui::Margin::same(16))
                .show(&mut cols[0], |ui| {
                    ui.horizontal(|ui| {
                        ui.heading("Receive FLOP");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add_enabled(!bal_loading, egui::Button::new(if bal_loading { "Refreshing..." } else { "Refresh" }))
                                .clicked()
                            {
                                self.refresh_balance();
                            }
                        });
                    });
                    ui.separator();

                    match bal_guard.as_ref() {
                        Some(Ok(b)) => {
                            ui.label(
                                egui::RichText::new(format!("{} FLOP", b.free_flop()))
                                    .size(26.0)
                                    .strong()
                                    .color(egui::Color32::from_rgb(74, 222, 128)),
                            );
                            ui.label(
                                egui::RichText::new(format!(
                                    "Reserved: {} FLOP  ·  Frozen: {} FLOP  ·  Nonce: {}",
                                    b.reserved_flop(),
                                    b.frozen_flop(),
                                    b.nonce
                                ))
                                .small()
                                .weak(),
                            );
                        }
                        Some(Err(e)) => {
                            ui.colored_label(egui::Color32::from_rgb(248, 113, 113), format!("Balance error: {e}"));
                        }
                        None => {
                            ui.label("Loading on-chain balance...");
                        }
                    }

                    ui.add_space(10.0);
                    ui.label(egui::RichText::new("SS58 Address (Prefix 42)").small().weak());
                    ui.monospace(&wallet.ss58);
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui.button("Copy Address").clicked() {
                            ctx.copy_text(wallet.ss58.clone());
                            self.status_msg = "Copied SS58 address".into();
                        }
                        if let Some(ex) = self.network.explorer_account_url(&wallet.ss58) {
                            ui.hyperlink_to("View on Explorer", ex);
                        }
                    });

                    if let Some((ref cached_addr, w, ref px)) = self.cached_qr {
                        if cached_addr == &wallet.ss58 {
                            ui.add_space(12.0);
                            Self::draw_qr(ui, w, px, 4.0);
                        }
                    }

                    ui.add_space(12.0);
                    ui.separator();
                    let toggle_lbl = if self.reveal_mnemonic {
                        "Hide Recovery Phrase"
                    } else {
                        "Backup Recovery Phrase (Hidden)"
                    };
                    if ui.button(toggle_lbl).clicked() {
                        self.reveal_mnemonic = !self.reveal_mnemonic;
                    }
                    if self.reveal_mnemonic {
                        ui.add_space(4.0);
                        if let Some(ref phrase) = wallet.mnemonic {
                            ui.colored_label(
                                egui::Color32::from_rgb(251, 191, 36),
                                "Keep offline and never share:",
                            );
                            ui.monospace(phrase);
                            if ui.button("Copy Phrase").clicked() {
                                ctx.copy_text(phrase.clone());
                                self.status_msg = "Copied recovery phrase".into();
                            }
                        } else {
                            ui.label("Imported from raw 0x hex seed (no BIP39 phrase stored).");
                        }
                    }
                });

            // Right: Send FLOP
            egui::Frame::new()
                .fill(egui::Color32::from_rgb(18, 22, 31))
                .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(38, 46, 62)))
                .corner_radius(10.0)
                .inner_margin(egui::Margin::same(16))
                .show(&mut cols[1], |ui| {
                    ui.heading("Send FLOP");
                    ui.label(egui::RichText::new(format!("Network: {} ({})", self.network.as_str(), self.network.http_rpc())).small().weak());
                    ui.separator();

                    ui.label("Recipient SS58 Address");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.send_to)
                            .hint_text("5...")
                            .desired_width(f32::INFINITY),
                    );
                    if !self.send_to.trim().is_empty() {
                        if validate_ss58(&self.send_to) {
                            ui.colored_label(egui::Color32::from_rgb(74, 222, 128), "✓ Valid SS58 address");
                        } else {
                            ui.colored_label(egui::Color32::from_rgb(248, 113, 113), "✗ Invalid SS58 checksum");
                        }
                    }

                    ui.add_space(10.0);
                    ui.label("Transfer Mode");
                    ui.horizontal(|ui| {
                        ui.radio_value(&mut self.send_mode, TransferMode::KeepAlive, "Keep Alive");
                        ui.radio_value(&mut self.send_mode, TransferMode::AllowDeath, "Allow Death");
                        ui.radio_value(&mut self.send_mode, TransferMode::All, "Transfer All");
                    });

                    ui.add_space(10.0);
                    if !matches!(self.send_mode, TransferMode::All) {
                        ui.label("Amount (FLOP)");
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.send_amount)
                                    .hint_text("0.0")
                                    .desired_width(200.0),
                            );
                            if ui.button("MAX").clicked() {
                                if let Some(Ok(ref b)) = bal_guard {
                                    self.send_amount = format_planck_to_flop(b.transferable_planck(), 6);
                                }
                            }
                        });
                    } else {
                        ui.colored_label(
                            egui::Color32::from_rgb(251, 191, 36),
                            "Sends entire transferable balance (may reap account below existential deposit).",
                        );
                    }

                    ui.add_space(14.0);
                    let sending = *self.send_loading.lock().unwrap();
                    let send_btn = egui::Button::new(
                        egui::RichText::new(if sending { "Signing & Submitting..." } else { "Send FLOP" })
                            .strong()
                            .color(egui::Color32::WHITE),
                    )
                    .fill(egui::Color32::from_rgb(37, 99, 235))
                    .min_size(egui::vec2(180.0, 38.0));
                    if ui.add_enabled(!sending, send_btn).clicked() {
                        self.start_send();
                    }

                    ui.add_space(10.0);
                    let send_res = self.send_state.lock().unwrap().clone();
                    if let Some(res) = send_res {
                        match res {
                            Ok(rcpt) => {
                                egui::Frame::new()
                                    .fill(egui::Color32::from_rgb(16, 42, 28))
                                    .corner_radius(6.0)
                                    .inner_margin(egui::Margin::same(10))
                                    .show(ui, |ui| {
                                        ui.colored_label(egui::Color32::from_rgb(74, 222, 128), "Transfer submitted!");
                                        ui.monospace(&rcpt.tx_hash);
                                        if ui.button("Copy Tx Hash").clicked() {
                                            ctx.copy_text(rcpt.tx_hash.clone());
                                        }
                                    });
                            }
                            Err(e) => {
                                ui.colored_label(egui::Color32::from_rgb(248, 113, 113), format!("Send failed: {e}"));
                            }
                        }
                    }
                });
        });
    }

    fn ui_models_tab(&mut self, ui: &mut egui::Ui) {
        ui.columns(2, |cols| {
            // Left: releases.json catalog
            cols[0].horizontal(|ui| {
                ui.strong("Registered Models");
                ui.checkbox(&mut self.only_fitting, "Fits my GPU");
                if ui.button("Refresh").clicked() {
                    let m = self.manifest.clone();
                    self.auto_selected = false;
                    thread::spawn(move || {
                        *m.lock().unwrap() = Some(fetch_releases(DEFAULT_RELEASES_URL));
                    });
                }
            });
            cols[0].separator();
            let max_vram = self.max_vram_mb();
            let guard = self.manifest.lock().unwrap();
            match guard.as_ref() {
                None => {
                    cols[0].label("Fetching https://flop.network/releases.json...");
                }
                Some(Err(e)) => {
                    cols[0].colored_label(egui::Color32::RED, format!("Failed: {e}"));
                }
                Some(Ok(man)) => {
                    egui::ScrollArea::vertical().max_height(460.0).show(&mut cols[0], |ui| {
                        for (i, entry) in man.models.iter().enumerate() {
                            if self.only_fitting && max_vram > 0 && !entry.fits_vram_mb(max_vram) {
                                continue;
                            }
                            let selected = self.selected_idx == Some(i);
                            let badge = if entry.phase == 1 { "P1" } else { "P2" };
                            let text = format!(
                                "[{badge}] {} ({:.1}G · {})",
                                entry.name, e_arch_vram(entry.est_vram_gb), entry.arch
                            );
                            if ui.selectable_label(selected, text).clicked() {
                                self.selected_idx = Some(i);
                            }
                        }
                    });
                }
            }
            drop(guard);

            // Right: Setup & Worker bundle + telemetry
            egui::Frame::new()
                .fill(egui::Color32::from_rgb(18, 22, 31))
                .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(38, 46, 62)))
                .corner_radius(10.0)
                .inner_margin(egui::Margin::same(16))
                .show(&mut cols[1], |ui| {
                    ui.heading("Setup & Worker Bundle");
                    ui.separator();
                    egui::Grid::new("setup_grid")
                        .num_columns(2)
                        .spacing([10.0, 8.0])
                        .show(ui, |ui| {
                            ui.label("Checkpoint dir");
                            ui.text_edit_singleline(&mut self.model_dir);
                            ui.end_row();
                            ui.label("Bind address");
                            ui.text_edit_singleline(&mut self.bind_addr);
                            ui.end_row();
                            ui.label("Inference API key");
                            ui.add(egui::TextEdit::singleline(&mut self.api_key).password(true));
                            ui.end_row();
                            ui.label("Public host");
                            ui.text_edit_singleline(&mut self.public_host);
                            ui.end_row();
                            ui.label("Bundle dir");
                            ui.text_edit_singleline(&mut self.bundle_dir);
                            ui.end_row();
                            ui.label("app.modgrad.com URL");
                            ui.text_edit_singleline(&mut self.obs_url);
                            ui.end_row();
                            ui.label("Obs token (opt)");
                            ui.add(egui::TextEdit::singleline(&mut self.obs_token).password(true));
                            ui.end_row();
                        });

                    ui.add_space(10.0);
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Download Checkpoint").clicked() {
                            if let Some(entry) = self.selected_entry() {
                                if let (Some(repo), Some(rev)) = (entry.repo.clone(), entry.revision.clone()) {
                                    let out = PathBuf::from(&self.model_dir);
                                    let st = self.download_state.clone();
                                    *st.lock().unwrap() = Some(format!("Downloading {repo}@{rev}..."));
                                    thread::spawn(move || {
                                        let st_cb = st.clone();
                                        let res = fetch_model_snapshot(&repo, &rev, &out, move |name, i, total| {
                                            *st_cb.lock().unwrap() = Some(format!("[{i}/{total}] {name}"));
                                        });
                                        *st.lock().unwrap() = Some(match res {
                                            Ok(files) => format!("Downloaded {} files to {}", files.len(), out.display()),
                                            Err(e) => format!("Download error: {e}"),
                                        });
                                    });
                                } else {
                                    self.status_msg = "Selected model has no HF repo/revision metadata".into();
                                }
                            } else {
                                self.status_msg = "Select a model on the left first".into();
                            }
                        }

                        if ui.button("Verify MODEL_HASH").clicked() {
                            match pack_dir(&PathBuf::from(&self.model_dir)) {
                                Ok(p) => {
                                    self.status_msg = format!(
                                        "Verified {} files · content=0x{}..",
                                        p.files.len(),
                                        &p.content_root[..12]
                                    );
                                }
                                Err(e) => self.status_msg = format!("Verify failed: {e}"),
                            }
                        }

                        if ui.button("Generate Worker Bundle").clicked() {
                            if let Some(entry) = self.selected_entry() {
                                let man = self
                                    .manifest
                                    .lock()
                                    .unwrap()
                                    .as_ref()
                                    .and_then(|r| r.as_ref().ok())
                                    .cloned();
                                let out = PathBuf::from(&self.bundle_dir);
                                match write_worker_bundle(
                                    &out,
                                    &entry,
                                    &PathBuf::from(&self.model_dir),
                                    &self.public_host,
                                    self.network.as_str(),
                                    &self.api_key,
                                    "replace-with-session-token",
                                    8000,
                                    man.as_ref(),
                                ) {
                                    Ok(files) => {
                                        let signer_note = if let Some(ref w) = self.wallet {
                                            match write_signer_into_bundle(&out, &w.seed_hex()) {
                                                Ok(_) => " + wallet signer (0600)",
                                                Err(_) => "",
                                            }
                                        } else {
                                            ""
                                        };
                                        self.status_msg = format!(
                                            "Wrote {} files{signer_note} to {}",
                                            files.len(),
                                            self.bundle_dir
                                        );
                                    }
                                    Err(e) => self.status_msg = format!("Config error: {e}"),
                                }
                            } else {
                                self.status_msg = "Select a model on the left first".into();
                            }
                        }
                    });

                    if let Some(msg) = self.download_state.lock().unwrap().as_ref() {
                        ui.add_space(6.0);
                        ui.monospace(msg);
                    }
                });
        });
    }
}

fn e_arch_vram(v: f32) -> f32 {
    v
}

impl eframe::App for MinerGui {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        ctx.request_repaint_after(std::time::Duration::from_millis(250));
        self.maybe_auto_select_model();

        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = egui::Color32::from_rgb(12, 14, 20);
        visuals.window_fill = egui::Color32::from_rgb(18, 21, 28);
        ctx.set_visuals(visuals);

        // Top status bar
        egui::TopBottomPanel::top("header").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("modgrad FLOP Miner");
                ui.separator();

                let prev_net = self.network;
                egui::ComboBox::from_id_salt("net_combo")
                    .width(90.0)
                    .selected_text(self.network.as_str())
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.network, FlopNetwork::Testnet, "testnet");
                        ui.selectable_value(&mut self.network, FlopNetwork::Devnet, "devnet");
                    });
                if self.network != prev_net {
                    *self.balance_state.lock().unwrap() = None;
                    self.refresh_balance();
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let running = self.server.is_some();
                    let label = if running { "● MINING" } else { "○ IDLE" };
                    let color = if running {
                        egui::Color32::from_rgb(74, 222, 128)
                    } else {
                        egui::Color32::GRAY
                    };
                    ui.colored_label(color, label);
                    ui.separator();

                    let wallet_pill = match &self.wallet {
                        Some(w) => {
                            let bal = self
                                .current_balance()
                                .map(|b| format!("{} FLOP", b.free_flop()))
                                .unwrap_or_else(|| "...".into());
                            format!("{} · {bal}", short_ss58(&w.ss58))
                        }
                        None => "Set up Wallet".into(),
                    };
                    if ui.button(wallet_pill).clicked() {
                        self.tab = Tab::Wallet;
                    }
                });
            });

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.tab, Tab::Mine, "  Mine  ");
                ui.selectable_value(&mut self.tab, Tab::Wallet, "  Wallet  ");
                ui.selectable_value(&mut self.tab, Tab::Models, "  Models & Setup  ");
                ui.separator();
                ui.label(egui::RichText::new(&self.status_msg).weak().small());
            });
        });

        egui::CentralPanel::default().show(ctx, |ui| match self.tab {
            Tab::Mine => self.ui_mine_tab(ui),
            Tab::Wallet => self.ui_wallet_tab(ui, ctx),
            Tab::Models => self.ui_models_tab(ui),
        });
    }
}

fn main() -> eframe::Result<()> {
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1120.0, 720.0]),
        ..Default::default()
    };
    eframe::run_native(
        "modgrad FLOP Miner",
        opts,
        Box::new(|cc| Ok(Box::new(MinerGui::new(cc)))),
    )
}
