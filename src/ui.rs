//! UI module using egui
//! Provides a GUI window with a service list, per-service context-window
//! control, start/stop controls, and an in-window log panel.

use std::collections::HashMap;
use std::process::Command;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use egui::text::LayoutJob;
use egui::{Color32, Context, FontId, RichText, Sense, Ui};
use once_cell::sync::Lazy;

use crate::config::{ServiceConfig, load_config};
use crate::lock::ProcessLock;
use crate::run;
use crate::service::{ServiceController, ServiceState};
use crate::vram;

static LOGS_CACHE: Lazy<Mutex<HashMap<String, String>>> = Lazy::new(|| Mutex::new(HashMap::new()));

/// Lock the log cache, recovering from poisoning: a panic in a background
/// fetch thread must not take down the GUI.
fn logs_cache_lock() -> MutexGuard<'static, HashMap<String, String>> {
    LOGS_CACHE.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Debug, Clone, PartialEq)]
enum ConfirmAction {
    Start(String),
    Stop(String),
    Toggle(String),
}

struct ServiceInfo {
    name: String,
    config: ServiceConfig,
    controller: ServiceController,
    state: ServiceState,
    healthy: bool,
    loading: bool,
    /// Setup name derived from the unit (`llm-server@<name>.service`).
    /// `None` means the unit is not a template unit — no setup file, hence
    /// no context control for this service.
    setup_name: Option<String>,
    /// Currently configured `ctx_size` from the setup file.
    ctx_value: Option<u32>,
    /// Currently configured `parallel` from the setup file; `None` means
    /// the server's auto default (this build: 4 unified slots, 4× KV cost).
    parallel_value: Option<u32>,
    /// Live slider values, persisted across frames. The sliders bind to
    /// these instead of per-frame locals so the save-on-release cannot be
    /// missed when the release frame still counts as a drag (a local
    /// `val` would snap back to the saved value before it ever saved).
    ctx_live: u32,
    parallel_live: u32,
    /// VRAM-derived maximum context, refreshed on load and on state changes.
    ctx_estimate: Option<vram::CtxEstimate>,
    /// Non-fatal note about the estimate (setup file problem, fallback).
    ctx_note: Option<String>,
    /// Port from the setup spec (for same-port conflict warnings in
    /// parallel mode; `None` when there is no setup file).
    port: Option<u16>,
}

/// Laid-out log text, cached so the journal panel doesn't re-run egui's
/// text layout (~200 monospace lines) on every frame. Keyed on (unit,
/// text, wrap width): any change re-lays-out once.
struct LogGalley {
    unit: String,
    text: String,
    width: f32,
    galley: std::sync::Arc<egui::Galley>,
}

/// Result of one background poll cycle (service states + free VRAM +
/// context estimates), delivered to the UI thread via an mpsc channel
/// (never blocking).
struct PollBatch {
    /// One entry per configured service (config order): (name, state, healthy).
    states: Vec<(String, ServiceState, bool)>,
    /// Free GPU VRAM from this cycle.
    free: Option<u64>,
    /// One entry per service that has a setup file, keyed by setup name.
    estimates: Vec<(String, Result<vram::CtxEstimate, String>)>,
}

struct App {
    services: Vec<ServiceInfo>,
    confirm_action: Option<ConfirmAction>,
    pending_action: Option<ConfirmAction>,
    selected_log_service: Option<String>,
    /// Last failed action's error, shown above the service list (cleared on
    /// the next successful action).
    last_error: Option<String>,
    /// Free GPU VRAM (GiB display helper) from the last poll batch.
    gpu_free_mib: Option<u64>,
    /// Finished background poll cycles, applied on the next frame.
    poll_rx: std::sync::mpsc::Receiver<PollBatch>,
    /// Wakes the poller early (Refresh button, a saved slider value). Can
    /// only fail once the GUI is dropped — always ignored.
    poll_trigger_tx: std::sync::mpsc::Sender<()>,
    /// Parallel mode: starting a service does not stop the other running
    /// services of its group (default: exclusive group swap, the VRAM-safe
    /// behavior). Per-session: a new GUI starts in exclusive mode.
    parallel: bool,
    /// Cached laid-out journal for the log panel (see [`LogGalley`]).
    log_galley: Option<LogGalley>,
}

impl App {
    fn load() -> Result<Self, String> {
        let cfg = load_config().map_err(|e| format!("Failed to load config: {}", e))?;
        let mut services = Vec::new();
        for (name, svc_cfg) in cfg.services {
            let controller = ServiceController::new(svc_cfg.clone(), None);
            let (setup_name, ctx_value, parallel_value, ctx_note, port) =
                match run::setup_name_from_unit(&svc_cfg.unit) {
                    Some(setup) => match vram::load_spec_raw(&setup) {
                        Ok(spec) => (
                            Some(setup),
                            spec.flags.ctx_size,
                            spec.flags.parallel,
                            None,
                            Some(spec.server.port),
                        ),
                        Err(e) => (
                            Some(setup),
                            None,
                            None,
                            Some(format!("setup file: {e}")),
                            None,
                        ),
                    },
                    None => (None, None, None, None, None),
                };
            services.push(ServiceInfo {
                name,
                config: svc_cfg,
                controller,
                // Filled in by the first background poll cycle — the window
                // must not block on systemctl + health probes at startup.
                state: ServiceState::Unknown,
                healthy: false,
                loading: false,
                setup_name,
                ctx_value,
                parallel_value,
                ctx_live: ctx_value.unwrap_or(vram::MIN_CTX),
                parallel_live: parallel_value.unwrap_or(4),
                ctx_estimate: None,
                ctx_note,
                port,
            });
        }
        let (poll_tx, poll_rx) = std::sync::mpsc::channel();
        let (poll_trigger_tx, poll_trigger_rx) = std::sync::mpsc::channel();
        let mut app = Self {
            services,
            confirm_action: None,
            pending_action: None,
            selected_log_service: None,
            last_error: None,
            gpu_free_mib: None,
            poll_rx,
            poll_trigger_tx,
            parallel: false,
            log_galley: None,
        };
        app.selected_log_service = app.services.first().map(|s| s.name.clone());
        // The poller's first cycle runs immediately: it fills in the service
        // states, the "GPU free" readout, and the context estimates (the
        // slider shows the fallback max until the first batch lands).
        app.spawn_poller(poll_tx, poll_trigger_rx);
        if let Some(unit) = app.selected_log_service.as_ref().and_then(|n| {
            app.services
                .iter()
                .find(|s| &s.name == n)
                .map(|s| s.config.unit.clone())
        }) {
            Self::fetch_logs_async(&unit);
        }
        Ok(app)
    }

    /// Background poller: every 2 s (or immediately when the UI sends a
    /// trigger) re-queries every service's state (systemctl + health probe),
    /// the free GPU VRAM, and all context estimates — off the UI thread,
    /// because a per-service health probe can block for seconds when a
    /// server is half-dead, and that used to freeze the window. State-change
    /// notifications fire from here.
    ///
    /// `ServiceController` is stateless (config + logger), so the poller
    /// works on clones; the GUI's own copies handle start/stop.
    fn spawn_poller(
        &self,
        poll_tx: std::sync::mpsc::Sender<PollBatch>,
        trigger_rx: std::sync::mpsc::Receiver<()>,
    ) {
        let services: Vec<(String, String, ServiceController)> = self
            .services
            .iter()
            .map(|s| {
                (
                    s.name.clone(),
                    s.config.display_name.clone(),
                    s.controller.clone(),
                )
            })
            .collect();
        let setups: Vec<String> = self
            .services
            .iter()
            .filter_map(|s| s.setup_name.clone())
            .collect();
        std::thread::Builder::new()
            .name("llm-server-poller".into())
            .spawn(move || {
                // First observation: record without notifying.
                let mut prev_states: Option<Vec<(String, ServiceState)>> = None;
                loop {
                    // Estimates first: nvidia-smi + setup/GGUF reads are
                    // fast, while the state probes below (systemctl +
                    // health, up to ~10 s per half-dead service) must not
                    // delay them. A slider save triggers this cycle, so the
                    // slider max reacts within a frame instead of waiting
                    // out every probe.
                    //
                    // Always recompute, not just on state changes: free
                    // VRAM moves without a state transition (a stopped model
                    // releases its VRAM a few seconds *after* the state
                    // flips to Inactive, other GPU processes come and go),
                    // and the slider max + "GPU free" readout must track
                    // that.
                    let free = vram::query_free_vram_mib().ok();
                    let estimates = setups
                        .iter()
                        .map(|s| (s.clone(), vram::estimate_for_setup(s, free)))
                        .collect();
                    // The UI is gone if the receiver was dropped — nothing
                    // left to report to.
                    if poll_tx
                        .send(PollBatch {
                            states: Vec::new(),
                            free,
                            estimates,
                        })
                        .is_err()
                    {
                        break;
                    }
                    let mut states = Vec::with_capacity(services.len());
                    for (name, display, controller) in &services {
                        let (s, h) = controller.combined_state();
                        if let Some(prev) = &prev_states {
                            if prev
                                .iter()
                                .find(|(n, _)| n == name)
                                .is_some_and(|(_, p)| p != &s)
                            {
                                controller.notify(
                                    "Service state changed",
                                    &format!("{display} is now {s:?}"),
                                );
                            }
                        }
                        states.push((name.clone(), s, h));
                    }
                    prev_states = Some(
                        states
                            .iter()
                            .map(|(n, s, _)| (n.clone(), s.clone()))
                            .collect(),
                    );
                    // Second half of the cycle: the states batch re-sends
                    // the free-VRAM value taken above (no re-query) so the
                    // UI's readout never goes stale between the two.
                    if poll_tx
                        .send(PollBatch {
                            states,
                            free,
                            estimates: Vec::new(),
                        })
                        .is_err()
                    {
                        break;
                    }
                    // Sleep until the next 2 s tick, or wake early for a
                    // trigger (Refresh button, a saved slider value).
                    let _ = trigger_rx.recv_timeout(Duration::from_secs(2));
                }
            })
            .ok();
    }

    /// Apply one finished poll cycle to the services.
    fn apply_poll(&mut self, batch: PollBatch) {
        self.gpu_free_mib = batch.free;
        for (name, state, healthy) in batch.states {
            if let Some(svc) = self.services.iter_mut().find(|s| s.name == name) {
                svc.state = state;
                svc.healthy = healthy;
            }
        }
        for (setup, res) in batch.estimates {
            let Some(svc) = self
                .services
                .iter_mut()
                .find(|s| s.setup_name.as_deref() == Some(setup.as_str()))
            else {
                continue;
            };
            match res {
                Ok(est) => {
                    svc.ctx_note = if est.warnings.is_empty() {
                        None
                    } else {
                        Some(est.warnings.join("; "))
                    };
                    svc.ctx_estimate = Some(est);
                }
                Err(e) => {
                    svc.ctx_estimate = None;
                    svc.ctx_note = Some(e);
                }
            }
        }
    }

    /// Drain finished poll cycles (non-blocking). Returns true if anything
    /// was applied, so the caller can request an immediate repaint.
    fn drain_poll(&mut self) -> bool {
        let mut landed = false;
        while let Ok(batch) = self.poll_rx.try_recv() {
            self.apply_poll(batch);
            landed = true;
        }
        landed
    }

    fn perform_action(&mut self, action: &ConfirmAction) -> Result<(), String> {
        let (name, act) = match action {
            ConfirmAction::Start(n) => (n.clone(), "start"),
            ConfirmAction::Stop(n) => (n.clone(), "stop"),
            ConfirmAction::Toggle(n) => (n.clone(), "toggle"),
        };
        let idx = self
            .services
            .iter()
            .position(|s| s.name == name)
            .ok_or_else(|| format!("Service '{}' not found", name))?;

        // Same serialization as the CLI's `toggle`/`activate`: hold the
        // non-blocking process lock for the whole action so a concurrent
        // `llm-server-ctl` command cannot interleave. If another command
        // holds it, fail fast with the lock's "already running" message.
        let _lock = ProcessLock::acquire().map_err(|e| format!("{}: {}", act, e))?;

        // Fresh (name, group, combined_state) for every configured service —
        // the same input shape the CLI feeds to `members_to_stop`.
        let mut entries: Vec<(String, String, ServiceState)> = self
            .services
            .iter()
            .map(|s| {
                let (state, _) = s.controller.combined_state();
                (s.name.clone(), s.config.group.clone(), state)
            })
            .collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        let target_state = entries
            .iter()
            .find(|(n, _, _)| n == &name)
            .map(|(_, _, state)| state.clone());

        // `toggle` starts iff the target is not running (same rule as the
        // CLI's `toggle_is_stop`).
        let is_start = match act {
            "start" => true,
            "stop" => false,
            _ => !target_state
                .as_ref()
                .map_or(false, crate::cli::toggle_is_stop),
        };

        let res = if is_start {
            // Exclusive groups: stop same-group peers before starting, exactly
            // like the CLI's `activate`/`toggle`, so two models in one group
            // never load at once. An already-Active target is a no-op there,
            // so it skips the peer stop (matching `activate`'s no-op rule).
            let peers = if self.parallel || matches!(target_state, Some(ServiceState::Active)) {
                Vec::new()
            } else {
                crate::cli::members_to_stop(&name, &entries)
            };
            let mut stopped = Vec::new();
            for peer in peers {
                let Some(p) = self.services.iter_mut().find(|s| s.name == peer) else {
                    continue;
                };
                p.loading = true;
                let r = p.controller.stop();
                p.loading = false;
                if let Err(e) = r {
                    return Err(format!(
                        "Failed to stop '{}' before starting '{}': {:?} (stopped: {})",
                        peer,
                        name,
                        e,
                        stopped.join(", ")
                    ));
                }
                stopped.push(peer);
            }
            let svc = &mut self.services[idx];
            svc.loading = true;
            let r = svc.controller.start();
            svc.loading = false;
            r.map_err(|e| {
                format!(
                    "Failed to start '{}': {:?} (stopped: {})",
                    name,
                    e,
                    stopped.join(", ")
                )
            })
        } else {
            let svc = &mut self.services[idx];
            svc.loading = true;
            let r = svc.controller.stop();
            svc.loading = false;
            r.map_err(|e| format!("Failed to stop '{}': {:?}", name, e))
        };

        let svc = &mut self.services[idx];
        let (s, h) = svc.controller.combined_state();
        svc.state = s;
        svc.healthy = h;
        res
    }

    /// Services in the same group that a start of `name` would stop first
    /// (exclusive mode only; parallel mode never auto-stops peers). Uses
    /// the cached polled state — good enough for the confirm dialog.
    fn peers_to_stop(&self, name: &str) -> Vec<String> {
        if self.parallel {
            return Vec::new();
        }
        let mut entries: Vec<(String, String, ServiceState)> = self
            .services
            .iter()
            .map(|s| (s.name.clone(), s.config.group.clone(), s.state.clone()))
            .collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        let target = entries
            .iter()
            .find(|(n, _, _)| n == name)
            .map(|(_, _, state)| state.clone());
        if matches!(target, Some(ServiceState::Active)) {
            return Vec::new();
        }
        crate::cli::members_to_stop(name, &entries)
    }

    /// Display name of an active service already bound to `name`'s port —
    /// in parallel mode a start there would fail the port pre-flight.
    fn port_conflict(&self, name: &str) -> Option<String> {
        let target = self.services.iter().find(|s| s.name == name)?;
        let port = target.port?;
        self.services
            .iter()
            .find(|s| {
                s.name != name && s.port == Some(port) && matches!(s.state, ServiceState::Active)
            })
            .map(|s| s.config.display_name.clone())
    }

    /// Fetch `journalctl` for a unit in a background thread and store the
    /// result in the log cache.
    fn fetch_logs_async(unit: &str) {
        let unit = unit.to_string();
        std::thread::spawn(move || {
            let logs = fetch_logs_static(&unit);
            logs_cache_lock().insert(unit, logs);
        });
    }
}

fn state_color(state: &ServiceState, healthy: bool) -> Color32 {
    match state {
        ServiceState::Active if healthy => Color32::from_rgb(0, 200, 0),
        ServiceState::Active => Color32::from_rgb(255, 165, 0),
        ServiceState::Inactive => Color32::from_rgb(150, 150, 150),
        ServiceState::Activating | ServiceState::Deactivating => Color32::from_rgb(100, 100, 255),
        ServiceState::Failed => Color32::from_rgb(255, 0, 0),
        ServiceState::Unhealthy => Color32::from_rgb(255, 100, 0),
        ServiceState::Unknown => Color32::from_rgb(200, 200, 200),
        ServiceState::Loading => Color32::from_rgb(0x9a, 0x6e, 0xe8),
    }
}

fn state_label(state: &ServiceState) -> &'static str {
    match state {
        ServiceState::Active => "Active",
        ServiceState::Inactive => "Inactive",
        ServiceState::Activating => "Activating",
        ServiceState::Deactivating => "Deactivating",
        ServiceState::Failed => "Failed",
        ServiceState::Unknown => "Unknown",
        ServiceState::Unhealthy => "Unhealthy",
        ServiceState::Loading => "Loading",
    }
}

/// Format a number with thousands separators (Rust's `format!` has no `,`).
fn thousands(n: u32) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn fetch_logs_static(unit: &str) -> String {
    let output = Command::new("journalctl")
        .args(["-u", unit, "-n", "200", "--no-pager"])
        .output();
    match output {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).to_string(),
        _ => "Failed to fetch logs".to_string(),
    }
}

impl App {
    fn ui(&mut self, ctx: &Context) {
        // Apply service states / VRAM / estimates computed on the poller
        // thread; repaint immediately when a batch lands.
        if self.drain_poll() {
            ctx.request_repaint();
        }

        // Process pending action
        if let Some(action) = self.pending_action.take() {
            match self.perform_action(&action) {
                Ok(()) => self.last_error = None,
                Err(e) => self.last_error = Some(e),
            }
        }

        // Logs live in a resizable bottom panel inside the main window —
        // shown first so it reserves its space before the central panel.
        egui::TopBottomPanel::bottom("log_panel")
            .default_height(240.0)
            .min_height(120.0)
            .resizable(true)
            .show(ctx, |ui| self.log_panel(ui));

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("LLM Server Indicator");
                // Manual refresh: wake the poller for an immediate state +
                // estimate cycle instead of waiting for the 2 s tick.
                if ui.button("Refresh").clicked() {
                    let _ = self.poll_trigger_tx.send(());
                }
                let parallel_resp = ui.checkbox(&mut self.parallel, "Parallel");
                parallel_resp.on_hover_text(
                    "When enabled, starting a service does not stop the other \
                     running services of its group. Models whose setups share \
                     a port still cannot run at the same time.",
                );
                if let Some(free) = self.gpu_free_mib {
                    ui.label(
                        RichText::new(format!("GPU free {:.1} GiB", free as f64 / 1024.0))
                            .weak()
                            .small(),
                    );
                }
            });
            if let Some(err) = &self.last_error {
                ui.colored_label(
                    Color32::from_rgb(255, 90, 90),
                    RichText::new(format!("Error: {err}")).small(),
                );
                ui.separator();
            }
            ui.separator();

            egui::ScrollArea::vertical().show(ui, |ui| {
                for svc in &mut self.services {
                    Self::service_card(
                        ui,
                        svc,
                        &mut self.confirm_action,
                        &mut self.last_error,
                        &self.poll_trigger_tx,
                    );
                    ui.add_space(10.0);
                }
            });
        });

        // Confirm dialog
        if let Some(action) = self.confirm_action.clone() {
            egui::Window::new("Confirm action")
                .collapsible(false)
                .resizable(false)
                .show(ctx, |ui| {
                    let (name, verb) = match &action {
                        ConfirmAction::Start(n) => (n, "start"),
                        ConfirmAction::Stop(n) => (n, "stop"),
                        ConfirmAction::Toggle(n) => (n, "toggle"),
                    };
                    ui.label(format!(
                        "Are you sure you want to {} service '{}'?",
                        verb, name
                    ));
                    if let ConfirmAction::Start(_) = &action {
                        if !self.parallel {
                            let peers = self.peers_to_stop(name);
                            if !peers.is_empty() {
                                ui.label(
                                    RichText::new(format!(
                                        "This will first stop: {}",
                                        peers.join(", ")
                                    ))
                                    .small(),
                                );
                            }
                        } else if let Some(other) = self.port_conflict(name) {
                            ui.label(
                                RichText::new(format!(
                                    "Warning: '{}' is already active on the same port — the start will fail until it is stopped.",
                                    other
                                ))
                                .small()
                                .color(Color32::from_rgb(255, 180, 80)),
                            );
                        }
                    }
                    ui.horizontal(|ui| {
                        if ui.button("Yes").clicked() {
                            self.pending_action = Some(action.clone());
                            self.confirm_action = None;
                        }
                        if ui.button("No").clicked() {
                            self.confirm_action = None;
                        }
                    });
                });
        }
    }

    /// One service card: status, unit, context-window slider, and controls.
    fn service_card(
        ui: &mut Ui,
        svc: &mut ServiceInfo,
        confirm_action: &mut Option<ConfirmAction>,
        last_error: &mut Option<String>,
        poll_trigger: &std::sync::mpsc::Sender<()>,
    ) {
        let color = state_color(&svc.state, svc.healthy);
        egui::Frame::group(ui.style())
            .inner_margin(8.0)
            .show(ui, |ui| {
                // Title row: status dot + label + name, health badge right-aligned
                ui.horizontal(|ui| {
                    ui.colored_label(color, RichText::new("●").strong());
                    ui.colored_label(
                        color,
                        RichText::new(state_label(&svc.state)).strong().size(15.0),
                    );
                    ui.label(RichText::new(&svc.config.display_name).size(15.0));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if svc.loading {
                            ui.spinner();
                        }
                        let (text, c) = if svc.healthy {
                            ("health ok", Color32::from_rgb(130, 220, 130))
                        } else {
                            ("health fail", Color32::from_rgb(255, 130, 130))
                        };
                        ui.label(RichText::new(text).small().color(c));
                    });
                });
                ui.label(
                    RichText::new(format!("unit {}", svc.config.unit))
                        .small()
                        .weak(),
                );

                // --- Context-window slider ---
                let setup = svc.setup_name.clone();
                // Locked while the model occupies (or is taking) VRAM: the value
                // only takes effect on the next start anyway.
                let locked = matches!(
                    svc.state,
                    ServiceState::Active
                        | ServiceState::Loading
                        | ServiceState::Activating
                        | ServiceState::Unhealthy
                );
                if let Some(setup_name) = setup {
                    let est = svc.ctx_estimate.clone();
                    let max = est
                        .as_ref()
                        .map(|e| e.max_ctx.max(vram::MIN_CTX))
                        .unwrap_or(vram::FALLBACK_MAX_CTX);
                    // --- Context-window slider ---
                    // The slider binds to a persistent live value (not a
                    // per-frame local): the value is saved once, when the
                    // pointer is no longer down. With a local, a release
                    // that still counts as a drag frame would be skipped
                    // and the next frame's fresh local would snap the
                    // slider back to the saved value — the edit was lost.
                    let before = svc
                        .ctx_value
                        .unwrap_or(vram::MIN_CTX)
                        .clamp(vram::MIN_CTX, max);
                    let mut shown = before;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("context").strong());
                        if locked {
                            ui.add_enabled(
                                false,
                                egui::Slider::new(&mut shown, vram::MIN_CTX..=max).text("ctx"),
                            );
                        } else {
                            svc.ctx_live = svc.ctx_live.clamp(vram::MIN_CTX, max);
                            let resp = ui.add(
                                egui::Slider::new(&mut svc.ctx_live, vram::MIN_CTX..=max)
                                    .text("ctx"),
                            );
                            shown = svc.ctx_live;
                            if !resp.is_pointer_button_down_on() && svc.ctx_live != before {
                                match vram::update_ctx_size(&setup_name, svc.ctx_live) {
                                    Ok(()) => {
                                        svc.ctx_value = Some(svc.ctx_live);
                                        let _ = poll_trigger.send(());
                                    }
                                    Err(e) => {
                                        *last_error = Some(format!(
                                            "Failed to save context {}: {e}",
                                            thousands(svc.ctx_live)
                                        ))
                                    }
                                }
                            }
                        }
                        ui.label(RichText::new(thousands(shown)).monospace().strong());
                        if locked {
                            ui.label(RichText::new("locked while running").weak().small());
                        }
                    });
                    // --- Parallel slots ---
                    // Unset = the server's auto default (this build: 4
                    // unified slots → 4× the -c KV cost); the readout shows
                    // that effective value. Dragging writes flags.parallel.
                    // Same persistent-live-value save pattern as the ctx
                    // slider above.
                    let p_before = svc.parallel_value.unwrap_or(4);
                    let mut p_shown = p_before;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("parallel").strong());
                        if locked {
                            ui.add_enabled(
                                false,
                                egui::Slider::new(&mut p_shown, 1..=64).text("slots"),
                            );
                        } else {
                            svc.parallel_live = svc.parallel_live.clamp(1, 64);
                            let resp = ui.add(
                                egui::Slider::new(&mut svc.parallel_live, 1..=64).text("slots"),
                            );
                            p_shown = svc.parallel_live;
                            if !resp.is_pointer_button_down_on() && svc.parallel_live != p_before {
                                match vram::update_parallel(&setup_name, svc.parallel_live) {
                                    Ok(()) => {
                                        svc.parallel_value = Some(svc.parallel_live);
                                        let _ = poll_trigger.send(());
                                    }
                                    Err(e) => {
                                        *last_error = Some(format!(
                                            "Failed to save parallel {}: {e}",
                                            svc.parallel_live
                                        ))
                                    }
                                }
                            }
                        }
                        ui.label(RichText::new(p_shown.to_string()).monospace().strong());
                        if svc.parallel_value.is_none() {
                            ui.label(RichText::new("auto = 4 slots, 4× KV").weak().small());
                        }
                        if locked {
                            ui.label(RichText::new("locked while running").weak().small());
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.add_space(12.0);
                        match &est {
                            Some(e) if e.estimated => {
                                let slots = if e.kv_slots > 1 {
                                    format!(", {}× slots", e.kv_slots)
                                } else {
                                    String::new()
                                };
                                let reserve = if e.compute_reserve_mib > 0 {
                                    format!(
                                        " − {:.1} GiB compute",
                                        e.compute_reserve_mib as f64 / 1024.0
                                    )
                                } else {
                                    String::new()
                                };
                                ui.label(
                                    RichText::new(format!(
                                    "max ≈ {}  (free {:.1} GiB − {:.1} GiB safety{reserve} − {:.1} GiB weights, 10% pad{slots})",
                                    thousands(e.max_ctx),
                                    e.free_vram_mib.unwrap_or(0) as f64 / 1024.0,
                                    vram::SAFETY_MARGIN_MIB as f64 / 1024.0,
                                    e.weights_on_gpu_mib as f64 / 1024.0
                                ))
                                    .small()
                                    .weak(),
                                );
                            }
                            Some(_) => {
                                ui.label(
                                    RichText::new(format!(
                                        "max {} (generic estimate)",
                                        thousands(max)
                                    ))
                                    .small()
                                    .weak(),
                                );
                            }
                            None => {
                                ui.label(
                                    RichText::new(format!("max {}", thousands(max)))
                                        .small()
                                        .weak(),
                                );
                            }
                        }
                        if let Some(note) = &svc.ctx_note {
                            ui.label(
                                RichText::new(note)
                                    .small()
                                    .color(Color32::from_rgb(255, 180, 80)),
                            );
                        }
                    });
                }

                // --- Controls ---
                ui.horizontal(|ui| {
                    let name = svc.name.clone();
                    if ui.button("Start").clicked() {
                        *confirm_action = Some(ConfirmAction::Start(name.clone()));
                    }
                    if ui.button("Stop").clicked() {
                        *confirm_action = Some(ConfirmAction::Stop(name.clone()));
                    }
                    if ui.button("Toggle").clicked() {
                        *confirm_action = Some(ConfirmAction::Toggle(name));
                    }
                });
            });
    }

    /// In-window log panel: service picker, refresh, and a monospace view of
    /// the selected service's journal.
    fn log_panel(&mut self, ui: &mut Ui) {
        let options: Vec<(String, String)> = self
            .services
            .iter()
            .map(|s| (s.name.clone(), s.config.display_name.clone()))
            .collect();
        let current = self.selected_log_service.clone();
        let current_display = options
            .iter()
            .find(|(n, _)| Some(n) == current.as_ref())
            .map(|(_, d)| d.clone());

        let mut picked: Option<String> = None;
        let mut refresh = false;
        ui.horizontal(|ui| {
            ui.label(RichText::new("Logs").strong());
            if let Some(label) = current_display {
                egui::ComboBox::new("log_service", label).show_ui(ui, |ui| {
                    for (name, display) in &options {
                        if ui
                            .selectable_label(Some(name) == current.as_ref(), display)
                            .clicked()
                        {
                            picked = Some(name.clone());
                            ui.close_menu();
                        }
                    }
                });
            }
            if ui.button("Refresh").clicked() {
                refresh = true;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new("journalctl, last 200 lines").weak().small());
            });
        });
        if let Some(name) = picked {
            self.selected_log_service = Some(name);
        }

        let unit: Option<String> = self
            .selected_log_service
            .as_ref()
            .and_then(|n| self.services.iter().find(|s| &s.name == n))
            .map(|s| s.config.unit.clone());

        if refresh {
            if let Some(u) = &unit {
                logs_cache_lock().remove(u);
                Self::fetch_logs_async(u);
            }
        }

        ui.separator();
        let text = match &unit {
            Some(u) => match logs_cache_lock().get(u).cloned() {
                Some(t) => t,
                None => {
                    Self::fetch_logs_async(u);
                    "Loading logs…".to_string()
                }
            },
            None => "No service selected".to_string(),
        };
        egui::ScrollArea::both()
            .stick_to_bottom(true)
            .show(ui, |ui| {
                // Cache the laid-out galley: egui has no content-keyed text
                // cache, so a plain label would re-run text layout on ~200
                // monospace lines every single frame (the main source of
                // drag/input lag in this window). Re-layout only happens
                // when the journal text or the panel width changes.
                let width = ui.available_width();
                let unit_key = unit.clone().unwrap_or_default();
                let reuse = self
                    .log_galley
                    .as_ref()
                    .filter(|c| {
                        c.unit == unit_key && c.text == text && (c.width - width).abs() < 1.0
                    })
                    .map(|c| c.galley.clone());
                let galley = match reuse {
                    Some(g) => g,
                    None => {
                        // Same layout a plain label would get: monospace
                        // 11.5, word-wrapping at the panel width.
                        let job = LayoutJob::simple(
                            text.clone(),
                            FontId::monospace(11.5),
                            ui.visuals().text_color(),
                            width,
                        );
                        let g = ui.painter().layout_job(job);
                        self.log_galley = Some(LogGalley {
                            unit: unit_key,
                            text: text.clone(),
                            width,
                            galley: g.clone(),
                        });
                        g
                    }
                };
                let (resp, painter) = ui.allocate_painter(galley.size(), Sense::hover());
                painter.galley(resp.rect.min, galley, ui.visuals().text_color());
            });
    }
}

/// Runs the egui window via `eframe`, which owns the event loop, the
/// OpenGL context, and the paint pass.
impl eframe::App for App {
    fn update(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        // Service states and estimates are polled on a background thread
        // (see `spawn_poller`); keep the window alive by scheduling the next
        // repaint — user interaction repaints on its own.
        self.ui(ctx);
        ctx.request_repaint_after(Duration::from_secs(2));
    }
}

pub fn run_gui() -> Result<(), String> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("LLM Server Indicator")
            .with_inner_size([820.0, 700.0]),
        // System theme detection is unreliable on Linux; keep the dark theme.
        follow_system_theme: false,
        default_theme: eframe::Theme::Dark,
        ..Default::default()
    };

    eframe::run_native(
        "LLM Server Indicator",
        options,
        // Config errors are surfaced in the UI (via `last_error`) rather than
        // aborting startup, so the user still sees the window (the poller
        // keeps the "GPU free" readout alive even with no services).
        // Note: `App::load()` already spawns its poller; only the fallback
        // path below needs its own channels (a second poller here used to
        // double every 2 s of systemctl/health work at startup).
        Box::new(|_| {
            let app = match App::load() {
                Ok(app) => app,
                Err(e) => {
                    let (poll_tx, poll_rx) = std::sync::mpsc::channel();
                    let (poll_trigger_tx, poll_trigger_rx) = std::sync::mpsc::channel();
                    let app = App {
                        services: Vec::new(),
                        confirm_action: None,
                        pending_action: None,
                        selected_log_service: None,
                        last_error: Some(e),
                        gpu_free_mib: None,
                        poll_rx,
                        poll_trigger_tx,
                        parallel: false,
                        log_galley: None,
                    };
                    app.spawn_poller(poll_tx, poll_trigger_rx);
                    app
                }
            };
            Box::new(app)
        }),
    )
    .map_err(|e| format!("Failed to run GUI: {}", e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ServiceConfig;
    use crate::service::ServiceState;

    fn make_info(name: &str, state: ServiceState, port: Option<u16>) -> ServiceInfo {
        let config = ServiceConfig {
            unit: format!("llm-server@{name}.service"),
            display_name: format!("{name} model"),
            health_url: "http://127.0.0.1:1/health".into(),
            group: "default".into(),
        };
        ServiceInfo {
            name: name.into(),
            controller: ServiceController::new(config.clone(), None),
            config,
            state,
            healthy: false,
            loading: false,
            setup_name: Some(name.into()),
            ctx_value: None,
            parallel_value: None,
            ctx_live: vram::MIN_CTX,
            parallel_live: 4,
            ctx_estimate: None,
            ctx_note: None,
            port,
        }
    }

    fn test_app(parallel: bool) -> App {
        let (_poll_tx, poll_rx) = std::sync::mpsc::channel();
        let (poll_trigger_tx, _poll_trigger_rx) = std::sync::mpsc::channel();
        App {
            services: vec![
                make_info("a", ServiceState::Active, Some(8080)),
                make_info("b", ServiceState::Inactive, Some(8080)),
                make_info("c", ServiceState::Inactive, Some(9090)),
            ],
            confirm_action: None,
            pending_action: None,
            selected_log_service: None,
            last_error: None,
            gpu_free_mib: None,
            poll_rx,
            poll_trigger_tx,
            parallel,
            log_galley: None,
        }
    }

    #[test]
    fn test_peers_to_stop_respects_parallel_mode() {
        // Exclusive (default): starting b stops the active same-group peer a.
        let app = test_app(false);
        assert_eq!(app.peers_to_stop("b"), vec!["a"]);
        // Starting the already-active service is a no-op: no peer stops.
        assert!(app.peers_to_stop("a").is_empty());
        // Parallel: peers are never auto-stopped.
        let app = test_app(true);
        assert!(app.peers_to_stop("b").is_empty());
        assert!(app.peers_to_stop("c").is_empty());
    }

    #[test]
    fn test_port_conflict_detection() {
        let app = test_app(true);
        // b shares port 8080 with active a → conflict.
        assert_eq!(app.port_conflict("b").as_deref(), Some("a model"));
        // c uses a different port → no conflict.
        assert_eq!(app.port_conflict("c").as_deref(), None);
        // The active service itself never conflicts with itself.
        assert_eq!(app.port_conflict("a").as_deref(), None);
    }

    #[test]
    fn test_port_conflict_requires_known_port() {
        let mut app = test_app(true);
        app.services[1].port = None; // no setup file → port unknown
        assert_eq!(app.port_conflict("b"), None);
    }

    #[test]
    fn test_state_label() {
        assert_eq!(state_label(&ServiceState::Active), "Active");
        assert_eq!(state_label(&ServiceState::Unhealthy), "Unhealthy");
        assert_eq!(state_label(&ServiceState::Loading), "Loading");
    }

    #[test]
    fn test_state_color_active_healthy() {
        let color = state_color(&ServiceState::Active, true);
        assert_eq!(color, Color32::from_rgb(0, 200, 0));
    }

    #[test]
    fn test_confirm_action_variants() {
        let a = ConfirmAction::Start("svc".into());
        match a {
            ConfirmAction::Start(n) => assert_eq!(n, "svc"),
            _ => panic!("wrong variant"),
        }
    }
}
