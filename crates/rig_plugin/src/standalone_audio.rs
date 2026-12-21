//! Crash-proof, persistent ultra-low-latency Standalone Audio I/O Engine (`ASIO` + `WASAPI/CPAL`).
//!
//! Designed specifically for live guitar playing in the Standalone executable:
//! - **Native 64-bit Windows ASIO (`asio_host`):** single synchronized full-duplex callback
//!   (`0` samples ring-buffer lag!), true selectable hardware buffer sizes (`32 / 64 / 128 / 256 / 512`),
//!   `Auto` selects the lowest safe latency (`~4–6 ms` hardware round-trip on MiniFuse 1), plus
//!   1-click native ASIO Control Panel launcher.
//! - **WASAPI / CPAL Low-Latency Fallback:** handles arbitrary callback sizes (including Windows
//!   shared-mode 1056-sample bursts without panicking), tight minimal-latency ring buffer, and
//!   works seamlessly alongside YouTube/Spotify or in explicit `None (No Input)` mode.
//! - **Persisted Settings:** `%APPDATA%\CleanRoomGuitarRig\standalone_audio.json` (remembers driver,
//!   ASIO/WASAPI input & output devices, input channel, sample rate, and buffer size).
//! - **Zero-Crash Guarantee:** Unplugged interfaces, missing ASIO drivers, or zero audio inputs
//!   NEVER panic — the app degrades gracefully to fallback/silence while keeping 100% of UI live.

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use crate::asio_host::{self, ActiveAsioStream, AsioDriverEntry};
use crate::{
    build_rig_boxed, AmpChoice, CabChoice, PreFxChoice, QualityChoice, RigPluginParams, UiTelemetry,
};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{
    BufferSize, Device, FromSample, Sample, SampleFormat, SampleRate, Stream, StreamConfig,
    SupportedBufferSize, SupportedStreamConfig,
};
use crossbeam::channel::{self, Sender};
use dsp_core::amp_genome::{AmpArchetype, AmpParams};
use dsp_core::living_cab::CabPreset;
use dsp_core::nam_a2::NamA2Quality;
use dsp_core::prefx::PreFxMode;
use dsp_core::{GuitarRig, RigParams};
use parking_lot::RwLock;
use rtrb::RingBuffer;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

const PROCESS_BLOCK_SIZE: usize = 32;
const RING_CAPACITY_SAMPLES: usize = 16_384;

/// Audio backend architecture selectable in Standalone Audio Settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AudioDriverKind {
    /// Native hardware ASIO driver (Windows x64 — lowest latency, full-duplex, 0 ring lag).
    Asio,
    /// OS shared audio via CPAL (WASAPI on Windows, CoreAudio on macOS, ALSA on Linux).
    #[default]
    Wasapi,
}

impl AudioDriverKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Asio => "ASIO",
            Self::Wasapi => {
                #[cfg(target_os = "windows")]
                {
                    "WASAPI"
                }
                #[cfg(target_os = "macos")]
                {
                    "CoreAudio"
                }
                #[cfg(not(any(target_os = "windows", target_os = "macos")))]
                {
                    "ALSA"
                }
            }
        }
    }
}

/// Which hardware input channel(s) to route into the mono guitar DI chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum InputChannelMode {
    /// Channel 1 (Left / Hi-Z Instrument input on MiniFuse 1, Scarlett, etc.).
    #[default]
    Ch1,
    /// Channel 2 (Right input).
    Ch2,
    /// Equal-gain mono sum `0.5 * (Ch1 + Ch2)`.
    SumLR,
}

impl InputChannelMode {
    pub fn as_u8(self) -> u8 {
        match self {
            Self::Ch1 => 0,
            Self::Ch2 => 1,
            Self::SumLR => 2,
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Ch2,
            2 => Self::SumLR,
            _ => Self::Ch1,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Ch1 => "Ch 1 (Inst / L)",
            Self::Ch2 => "Ch 2 (R)",
            Self::SumLR => "Sum L+R",
        }
    }
}

/// Preferred hardware audio buffer size. `Auto` prefers the **lowest safe latency**.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum BufferSizePref {
    /// Prefer the lowest safe hardware buffer size (e.g. `32`–`64` smp on ASIO, lowest on WASAPI).
    #[default]
    Auto,
    /// Explicit requested buffer size in frames (`32`, `64`, `128`, `256`, `512`).
    Fixed(u32),
}

impl BufferSizePref {
    pub fn label(self) -> String {
        match self {
            Self::Auto => "Auto".to_owned(),
            Self::Fixed(n) => format!("{n}"),
        }
    }
}

fn default_sample_rate() -> u32 {
    48_000
}

fn default_true() -> bool {
    true
}

/// Persisted standalone audio device preferences.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StandaloneAudioConfig {
    /// Active driver family (`ASIO` on Windows for ultra-low latency, or `WASAPI`).
    #[serde(default)]
    pub driver_kind: AudioDriverKind,
    /// Selected native ASIO driver name (e.g., `"MiniFuse ASIO Driver"`).
    #[serde(default)]
    pub asio_driver: Option<String>,
    /// Whether hardware input is active in ASIO mode (`false` = explicit No Input / Safe Offline).
    #[serde(default = "default_true")]
    pub asio_enable_input: bool,
    /// Selected WASAPI/CPAL input device name, or `None` for explicit "No Input (Disabled)".
    pub input_device: Option<String>,
    #[serde(default)]
    pub input_channel: InputChannelMode,
    /// Selected WASAPI/CPAL output device name, or `None` for "System Default Output".
    pub output_device: Option<String>,
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    #[serde(default)]
    pub buffer_size: BufferSizePref,
}

impl Default for StandaloneAudioConfig {
    fn default() -> Self {
        Self {
            driver_kind: AudioDriverKind::Wasapi,
            asio_driver: None,
            asio_enable_input: true,
            input_device: None,
            input_channel: InputChannelMode::Ch1,
            output_device: None,
            sample_rate: default_sample_rate(),
            buffer_size: BufferSizePref::Auto,
        }
    }
}

/// High-level state of the standalone audio input stream (for UI status LED & banner).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputStreamState {
    Active(String),
    Disabled,
    NoDevicesAvailable,
    MissingSaved(String),
    Error(String),
}

/// High-level state of the standalone audio output stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputStreamState {
    Active(String),
    NoDevicesAvailable,
    Error(String),
}

/// Immutable snapshot of audio drivers, devices, active streams, and hardware latencies for UI.
#[derive(Debug, Clone)]
pub struct AudioSnapshot {
    pub config: StandaloneAudioConfig,
    pub active_driver_kind: AudioDriverKind,
    pub asio_drivers: Vec<String>,
    pub asio_available: bool,
    pub input_devices: Vec<String>,
    pub output_devices: Vec<String>,
    pub default_output_name: Option<String>,
    pub input_state: InputStreamState,
    pub output_state: OutputStreamState,
    pub active_sample_rate: u32,
    pub active_input_sample_rate: u32,
    pub active_input_channels: u16,
    pub active_output_channels: u16,
    /// Reported total hardware round-trip latency in samples (ASIO `in + out`, or `0` if unknown).
    pub reported_rt_latency_samples: u32,
    pub config_path: PathBuf,
    pub last_notice: Option<String>,
}

enum AudioCommand {
    ApplyConfig {
        config: StandaloneAudioConfig,
        persist: bool,
    },
    RefreshDevices,
    OpenAsioControlPanel,
    Shutdown,
}

/// Shared, thread-safe controller connecting the Standalone UI to the background Audio Manager.
pub struct StandaloneAudioController {
    cmd_tx: Sender<AudioCommand>,
    snapshot: Arc<RwLock<AudioSnapshot>>,
    input_channel_atomic: Arc<AtomicU8>,
    raw_in_peak_bits: Arc<AtomicU32>,
    actual_out_block_frames: Arc<AtomicU32>,
    input_callbacks_seen: Arc<AtomicU64>,
    input_stream_failed: Arc<AtomicBool>,
    output_stream_failed: Arc<AtomicBool>,
    manager_thread: parking_lot::Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl StandaloneAudioController {
    /// Start the background audio manager, load persisted config (or smart-detect MiniFuse ASIO /
    /// WASAPI on first launch), and open audio streams safely with zero panic risk.
    pub fn start(params: Arc<RigPluginParams>, telemetry: Arc<UiTelemetry>) -> Arc<Self> {
        Self::start_with_config_path(params, telemetry, default_config_path())
    }

    /// Start the background audio manager using an explicit config path (for unit/integration tests).
    pub fn start_with_config_path(
        params: Arc<RigPluginParams>,
        telemetry: Arc<UiTelemetry>,
        config_path: PathBuf,
    ) -> Arc<Self> {
        let (input_devices, output_devices, default_input_name, default_output_name) =
            enumerate_host_devices();
        let asio_drivers = enumerate_asio_driver_names();
        let asio_available = !asio_drivers.is_empty();

        let (initial_config, had_saved_file) = match load_config_from_path(&config_path) {
            Some(cfg) => (cfg, true),
            None => {
                let smart = smart_initial_config(
                    &asio_drivers,
                    &input_devices,
                    default_input_name.as_deref(),
                    default_output_name.as_deref(),
                );
                if smart.asio_driver.is_some() || smart.input_device.is_some() {
                    let _ = save_config_to_path(&config_path, &smart);
                }
                (smart, false)
            }
        };

        let input_channel_atomic = Arc::new(AtomicU8::new(initial_config.input_channel.as_u8()));
        let raw_in_peak_bits = Arc::new(AtomicU32::new(0.0_f32.to_bits()));
        let actual_out_block_frames = Arc::new(AtomicU32::new(0));
        let input_callbacks_seen = Arc::new(AtomicU64::new(0));
        let input_stream_failed = Arc::new(AtomicBool::new(false));
        let output_stream_failed = Arc::new(AtomicBool::new(false));

        let init_input_state = match initial_config.driver_kind {
            AudioDriverKind::Asio => match (&initial_config.asio_driver, initial_config.asio_enable_input) {
                (Some(drv), true) if asio_drivers.iter().any(|d| d == drv) => {
                    InputStreamState::Active(drv.clone())
                }
                (Some(drv), true) => InputStreamState::MissingSaved(drv.clone()),
                _ => InputStreamState::Disabled,
            },
            AudioDriverKind::Wasapi => match &initial_config.input_device {
                None => {
                    if input_devices.is_empty() {
                        InputStreamState::NoDevicesAvailable
                    } else {
                        InputStreamState::Disabled
                    }
                }
                Some(name) if input_devices.iter().any(|d| d == name) => {
                    InputStreamState::Active(name.clone())
                }
                Some(name) => InputStreamState::MissingSaved(name.clone()),
            },
        };

        let initial_snapshot = AudioSnapshot {
            config: initial_config.clone(),
            active_driver_kind: initial_config.driver_kind,
            asio_drivers,
            asio_available,
            input_devices,
            output_devices,
            default_output_name,
            input_state: init_input_state,
            output_state: OutputStreamState::NoDevicesAvailable,
            active_sample_rate: initial_config.sample_rate,
            active_input_sample_rate: initial_config.sample_rate,
            active_input_channels: 0,
            active_output_channels: 0,
            reported_rt_latency_samples: 0,
            config_path: config_path.clone(),
            last_notice: if had_saved_file {
                None
            } else {
                Some("Auto-configured lowest-latency audio I/O (saved automatically).".to_owned())
            },
        };
        let snapshot = Arc::new(RwLock::new(initial_snapshot));

        let (cmd_tx, cmd_rx) = channel::bounded::<AudioCommand>(32);

        let mgr_snapshot = snapshot.clone();
        let mgr_in_ch = input_channel_atomic.clone();
        let mgr_raw_peak = raw_in_peak_bits.clone();
        let mgr_out_blk = actual_out_block_frames.clone();
        let mgr_in_cb = input_callbacks_seen.clone();
        let mgr_in_fail = input_stream_failed.clone();
        let mgr_out_fail = output_stream_failed.clone();

        let thread_handle = std::thread::Builder::new()
            .name("standalone-audio-mgr".to_owned())
            .stack_size(4 * 1024 * 1024)
            .spawn(move || {
                audio_manager_loop(
                    cmd_rx,
                    initial_config,
                    config_path,
                    params,
                    telemetry,
                    mgr_snapshot,
                    mgr_in_ch,
                    mgr_raw_peak,
                    mgr_out_blk,
                    mgr_in_cb,
                    mgr_in_fail,
                    mgr_out_fail,
                );
            })
            .ok();

        Arc::new(Self {
            cmd_tx,
            snapshot,
            input_channel_atomic,
            raw_in_peak_bits,
            actual_out_block_frames,
            input_callbacks_seen,
            input_stream_failed,
            output_stream_failed,
            manager_thread: parking_lot::Mutex::new(thread_handle),
        })
    }

    pub fn snapshot(&self) -> AudioSnapshot {
        let mut snap = self.snapshot.read().clone();
        if self.input_stream_failed.load(Ordering::Relaxed)
            && matches!(snap.input_state, InputStreamState::Active(_))
        {
            snap.input_state =
                InputStreamState::Error("Input device disconnected — click Refresh".to_owned());
        }
        if self.output_stream_failed.load(Ordering::Relaxed)
            && matches!(snap.output_state, OutputStreamState::Active(_))
        {
            snap.output_state =
                OutputStreamState::Error("Output device disconnected — click Refresh".to_owned());
        }
        snap
    }

    #[inline]
    pub fn raw_input_peak(&self) -> f32 {
        f32::from_bits(self.raw_in_peak_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn actual_output_block_frames(&self) -> u32 {
        self.actual_out_block_frames.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn input_callbacks_seen(&self) -> u64 {
        self.input_callbacks_seen.load(Ordering::Relaxed)
    }

    /// Switch between native `ASIO` (ultra-low latency) and `WASAPI` (shared), saving immediately.
    pub fn set_driver_kind(&self, kind: AudioDriverKind) {
        let mut cfg = {
            let snap = self.snapshot.read();
            let mut c = snap.config.clone();
            if c.driver_kind == kind {
                return;
            }
            c.driver_kind = kind;
            if kind == AudioDriverKind::Asio && c.asio_driver.is_none() {
                c.asio_driver = snap.asio_drivers.first().cloned();
            }
            c
        };
        if cfg.driver_kind == AudioDriverKind::Wasapi && cfg.input_device.is_none() {
            let snap = self.snapshot.read();
            let smart = smart_wasapi_input(
                &snap.input_devices,
                None,
                snap.default_output_name.as_deref(),
            );
            cfg.input_device = smart;
        }
        let _ = self.cmd_tx.try_send(AudioCommand::ApplyConfig {
            config: cfg,
            persist: true,
        });
    }

    /// Select an installed native ASIO driver (e.g., `"MiniFuse ASIO Driver"`).
    pub fn set_asio_driver(&self, driver_name: Option<String>) {
        let mut cfg = self.snapshot.read().config.clone();
        cfg.driver_kind = AudioDriverKind::Asio;
        if cfg.asio_driver == driver_name && cfg.asio_enable_input == driver_name.is_some() {
            return;
        }
        if let Some(name) = driver_name {
            cfg.asio_driver = Some(name);
            cfg.asio_enable_input = true;
        } else {
            cfg.asio_enable_input = false;
        }
        let _ = self.cmd_tx.try_send(AudioCommand::ApplyConfig {
            config: cfg,
            persist: true,
        });
    }

    /// Toggle hardware input ON/OFF in ASIO mode (`false` = explicit No Input, zero crash).
    pub fn set_asio_enable_input(&self, enable: bool) {
        let mut cfg = self.snapshot.read().config.clone();
        if cfg.asio_enable_input == enable {
            return;
        }
        cfg.asio_enable_input = enable;
        let _ = self.cmd_tx.try_send(AudioCommand::ApplyConfig {
            config: cfg,
            persist: true,
        });
    }

    /// Open the active ASIO driver's native hardware Control Panel dialog.
    pub fn open_asio_control_panel(&self) {
        let _ = self.cmd_tx.try_send(AudioCommand::OpenAsioControlPanel);
    }

    /// Select a WASAPI/CPAL input device (`None` = explicit No Input), apply, and persist.
    pub fn set_input_device(&self, device_name: Option<String>) {
        let mut cfg = self.snapshot.read().config.clone();
        if cfg.input_device == device_name && cfg.driver_kind == AudioDriverKind::Wasapi {
            return;
        }
        cfg.driver_kind = AudioDriverKind::Wasapi;
        cfg.input_device = device_name;
        let _ = self.cmd_tx.try_send(AudioCommand::ApplyConfig {
            config: cfg,
            persist: true,
        });
    }

    /// Switch mono input channel routing (`Ch 1` / `Ch 2` / `Sum L+R`) instantaneously without
    /// restarting the audio stream, and persist to disk.
    pub fn set_input_channel(&self, mode: InputChannelMode) {
        self.input_channel_atomic
            .store(mode.as_u8(), Ordering::Relaxed);
        let config_path;
        let cfg_to_save = {
            let mut snap = self.snapshot.write();
            if snap.config.input_channel == mode {
                return;
            }
            snap.config.input_channel = mode;
            config_path = snap.config_path.clone();
            snap.config.clone()
        };
        let _ = save_config_to_path(&config_path, &cfg_to_save);
    }

    /// Select a WASAPI/CPAL output device (`None` = System Default), apply, and persist.
    pub fn set_output_device(&self, device_name: Option<String>) {
        let mut cfg = self.snapshot.read().config.clone();
        if cfg.output_device == device_name {
            return;
        }
        cfg.output_device = device_name;
        let _ = self.cmd_tx.try_send(AudioCommand::ApplyConfig {
            config: cfg,
            persist: true,
        });
    }

    /// Change preferred sample rate (`44100`, `48000`, `96000`), apply, and persist.
    pub fn set_sample_rate(&self, sample_rate: u32) {
        let mut cfg = self.snapshot.read().config.clone();
        if cfg.sample_rate == sample_rate {
            return;
        }
        cfg.sample_rate = sample_rate;
        let _ = self.cmd_tx.try_send(AudioCommand::ApplyConfig {
            config: cfg,
            persist: true,
        });
    }

    /// Change preferred buffer size (`Auto`, `32`, `64`, `128`, `256`, `512`), apply, and persist.
    pub fn set_buffer_size(&self, pref: BufferSizePref) {
        let mut cfg = self.snapshot.read().config.clone();
        if cfg.buffer_size == pref {
            return;
        }
        cfg.buffer_size = pref;
        let _ = self.cmd_tx.try_send(AudioCommand::ApplyConfig {
            config: cfg,
            persist: true,
        });
    }

    pub fn refresh_devices(&self) {
        let _ = self.cmd_tx.try_send(AudioCommand::RefreshDevices);
    }

    pub fn shutdown(&self) {
        let _ = self.cmd_tx.send(AudioCommand::Shutdown);
        if let Some(handle) = self.manager_thread.lock().take() {
            let _ = handle.join();
        }
    }
}

// ============================================================================
// Persistent Config Helpers
// ============================================================================

pub fn default_config_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.trim().is_empty() {
                return PathBuf::from(appdata)
                    .join("CleanRoomGuitarRig")
                    .join("standalone_audio.json");
            }
        }
        if let Ok(profile) = std::env::var("USERPROFILE") {
            if !profile.trim().is_empty() {
                return PathBuf::from(profile)
                    .join(".cleanroom_guitar_rig")
                    .join("standalone_audio.json");
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg)
                    .join("CleanRoomGuitarRig")
                    .join("standalone_audio.json");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join(".config")
                    .join("CleanRoomGuitarRig")
                    .join("standalone_audio.json");
            }
        }
    }
    PathBuf::from("standalone_audio.json")
}

pub fn load_config_from_path(path: &Path) -> Option<StandaloneAudioConfig> {
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str::<StandaloneAudioConfig>(&raw).ok()
}

pub fn save_config_to_path(path: &Path, cfg: &StandaloneAudioConfig) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create config dir failed: {e}"))?;
        }
    }
    let json =
        serde_json::to_string_pretty(cfg).map_err(|e| format!("serialize config failed: {e}"))?;
    let tmp_path = path.with_extension("json.tmp");
    if std::fs::write(&tmp_path, &json).is_ok() && std::fs::rename(&tmp_path, path).is_ok() {
        return Ok(());
    }
    std::fs::write(path, json).map_err(|e| format!("write config failed: {e}"))
}

fn extract_device_family_tag(name: &str) -> Option<String> {
    let open = name.rfind('(')?;
    let close = name.rfind(')')?;
    if close > open + 1 {
        let tag = name[open + 1..close].trim();
        if !tag.is_empty() {
            return Some(tag.to_ascii_lowercase());
        }
    }
    None
}

fn score_guitar_input_name(name: &str, out_family_tag: Option<&str>) -> i32 {
    let low = name.to_ascii_lowercase();
    let mut score = 0_i32;

    if let Some(tag) = out_family_tag {
        if low.contains(tag) {
            score += 200;
        }
    }
    if low.starts_with("input 1") || low.contains("inst") || low.contains("hi-z") {
        score += 120;
    } else if low.starts_with("input") || low.contains("in 1") || low.contains("analog") {
        score += 90;
    } else if low.contains("line") {
        score += 40;
    }
    if low.contains("loopback") || low.contains("stereo mix") || low.contains("what u hear") {
        score -= 180;
    }
    if low.contains("virtual") || low.starts_with("mix ") {
        score -= 90;
    }
    if low.contains("webcam") || low.contains("headset") || low.contains("hands-free") {
        score -= 100;
    }
    score
}

fn smart_wasapi_input(
    input_devices: &[String],
    default_input_name: Option<&str>,
    default_output_name: Option<&str>,
) -> Option<String> {
    if input_devices.is_empty() {
        return None;
    }
    let out_tag = default_output_name.and_then(extract_device_family_tag);
    let best = input_devices
        .iter()
        .map(|name| (score_guitar_input_name(name, out_tag.as_deref()), name))
        .max_by_key(|(s, _)| *s);

    if let Some((best_score, best_name)) = best {
        if best_score >= 100 {
            return Some(best_name.clone());
        }
    }
    if let Some(def_in) = default_input_name {
        if input_devices.iter().any(|n| n == def_in) {
            return Some(def_in.to_owned());
        }
    }
    best.map(|(_, n)| n.clone())
}

fn is_dedicated_hardware_asio(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    !low.contains("asio4all")
        && !low.contains("fl studio")
        && !low.contains("realtek")
        && !low.contains("generic")
}

/// Choose the lowest-latency sensible first-launch configuration:
/// 1. If a dedicated hardware ASIO driver (e.g., `"MiniFuse ASIO Driver"`) is present, prefer
///    native `ASIO` with `BufferSizePref::Auto` (~4–6 ms hardware round-trip!).
/// 2. Always populate the best matching WASAPI input too so fallback/switching is instant.
/// 3. Never crashes even when both `asio_drivers` and `input_devices` are empty!
pub fn smart_initial_config(
    asio_drivers: &[String],
    input_devices: &[String],
    default_input_name: Option<&str>,
    default_output_name: Option<&str>,
) -> StandaloneAudioConfig {
    let mut cfg = StandaloneAudioConfig::default();
    cfg.input_device = smart_wasapi_input(input_devices, default_input_name, default_output_name);

    // Prefer a dedicated hardware ASIO driver matching the active interface (e.g. MiniFuse ASIO)
    let out_low = default_output_name
        .unwrap_or("")
        .to_ascii_lowercase();
    let best_asio = asio_drivers
        .iter()
        .find(|d| {
            is_dedicated_hardware_asio(d)
                && d.split_whitespace()
                    .next()
                    .map(|tok| tok.len() >= 4 && out_low.contains(&tok.to_ascii_lowercase()))
                    .unwrap_or(false)
        })
        .or_else(|| asio_drivers.iter().find(|d| is_dedicated_hardware_asio(d)));

    if let Some(drv) = best_asio {
        cfg.driver_kind = AudioDriverKind::Asio;
        cfg.asio_driver = Some(drv.clone());
        cfg.asio_enable_input = true;
    } else {
        cfg.driver_kind = AudioDriverKind::Wasapi;
        cfg.asio_driver = asio_drivers.first().cloned();
    }
    cfg
}

// ============================================================================
// Shared Zero-Allocation Real-Time DSP Runner (Used by BOTH ASIO & WASAPI)
// ============================================================================

struct StandaloneSmoothers {
    input_gain_db: f32,
    prefx_drive: f32,
    gain: f32,
    master: f32,
    output: f32,
    gate_amount: f32,
    bass: f32,
    mid: f32,
    treble: f32,
    tight: f32,
    resonance: f32,
    presence: f32,
    clarity: f32,
    impedance_depth: f32,
    speaker_drive: f32,
    room_mix: f32,
    initialized: bool,
}

impl StandaloneSmoothers {
    fn new() -> Self {
        Self {
            input_gain_db: 0.0,
            prefx_drive: 0.0,
            gain: 0.5,
            master: 0.5,
            output: 0.85,
            gate_amount: 0.35,
            bass: 0.5,
            mid: 0.5,
            treble: 0.5,
            tight: 0.5,
            resonance: 0.5,
            presence: 0.5,
            clarity: 0.0,
            impedance_depth: 0.0,
            speaker_drive: 0.0,
            room_mix: 0.0,
            initialized: false,
        }
    }

    #[inline]
    fn step(&mut self, params: &RigPluginParams, n_samples: usize, sample_rate: f32) {
        let dt_ms = (n_samples as f32) * 1000.0 / sample_rate.max(1.0);
        let a_fast = if self.initialized {
            1.0 - (-dt_ms / 5.0).exp()
        } else {
            1.0
        };
        let a_med = if self.initialized {
            1.0 - (-dt_ms / 15.0).exp()
        } else {
            1.0
        };
        self.initialized = true;

        #[inline]
        fn lerp(cur: &mut f32, target: f32, alpha: f32) {
            *cur += (target - *cur) * alpha;
        }

        lerp(&mut self.input_gain_db, params.input_gain_db.value(), a_fast);
        lerp(&mut self.prefx_drive, params.prefx_drive.value(), a_fast);
        lerp(&mut self.gain, params.gain.value(), a_fast);
        lerp(&mut self.master, params.master.value(), a_fast);
        lerp(&mut self.output, params.output.value(), a_fast);

        lerp(&mut self.gate_amount, params.gate_amount.value(), a_med);
        lerp(&mut self.bass, params.bass.value(), a_med);
        lerp(&mut self.mid, params.mid.value(), a_med);
        lerp(&mut self.treble, params.treble.value(), a_med);
        lerp(&mut self.tight, params.tight.value(), a_med);
        lerp(&mut self.resonance, params.resonance.value(), a_med);
        lerp(&mut self.presence, params.presence.value(), a_med);
        lerp(&mut self.clarity, params.clarity.value(), a_med);
        lerp(&mut self.impedance_depth, params.impedance_depth.value(), a_med);
        lerp(&mut self.speaker_drive, params.speaker_drive.value(), a_med);
        lerp(&mut self.room_mix, params.room_mix.value(), a_med);
    }
}

/// Real-time zero-allocation `GuitarRig` runner shared by ASIO and WASAPI audio callbacks.
pub struct StandaloneDspRunner {
    rig: Box<GuitarRig>,
    params: Arc<RigPluginParams>,
    telemetry: Arc<UiTelemetry>,
    smoothers: StandaloneSmoothers,
    prev_calib_btn: bool,
    in_peak_env: f32,
    out_peak_env: f32,
    peak_decay_per_block: f32,
    sample_rate: f32,
}

impl StandaloneDspRunner {
    pub fn new(
        sample_rate: f32,
        params: Arc<RigPluginParams>,
        telemetry: Arc<UiTelemetry>,
    ) -> Self {
        let sr = sample_rate.max(1.0);
        let rig = build_rig_boxed(sr);
        telemetry
            .latency_samples
            .store(rig.latency_samples(), Ordering::Relaxed);
        telemetry
            .sample_rate_bits
            .store(sr.to_bits(), Ordering::Relaxed);
        Self {
            rig,
            params,
            telemetry,
            smoothers: StandaloneSmoothers::new(),
            prev_calib_btn: false,
            in_peak_env: 0.0,
            out_peak_env: 0.0,
            peak_decay_per_block: (-(PROCESS_BLOCK_SIZE as f32) / (0.150 * sr)).exp(),
            sample_rate: sr,
        }
    }

    /// Process arbitrary block length `in_mono.len()` into stereo `out_l`, `out_r` in 32-sample
    /// chunks with **0 heap allocations** and **0 panics**.
    pub fn process_mono_to_stereo(&mut self, in_mono: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        let total = in_mono.len().min(out_l.len()).min(out_r.len());
        if total == 0 {
            return;
        }

        let calib_now = self.params.pickup_calib.value();
        let ui_calib_req = self.telemetry.calib_request.swap(false, Ordering::Relaxed);
        if (calib_now && !self.prev_calib_btn) || ui_calib_req {
            self.rig.start_pickup_calibration();
        }
        self.prev_calib_btn = calib_now;

        let bypass = self.params.bypass.value();
        let auto_hum = self.params.auto_hum.value();
        let cab_bypass = self.params.cab_bypass.value();
        let st = self.params.semitones.value() as f32;

        let arch = match self.params.amp_type.value() {
            AmpChoice::Clean => AmpArchetype::Clean,
            AmpChoice::Crunch => AmpArchetype::Crunch,
            AmpChoice::Rhythm => AmpArchetype::Rhythm,
            AmpChoice::Lead => AmpArchetype::Lead,
        };
        let amp_quality = match self.params.amp_quality.value() {
            QualityChoice::Full => NamA2Quality::Full,
            QualityChoice::Lite => NamA2Quality::Lite,
        };
        let prefx_mode = match self.params.prefx_mode.value() {
            PreFxChoice::Off => PreFxMode::Off,
            PreFxChoice::TsOverdrive => PreFxMode::TsOverdrive,
            PreFxChoice::TightBoost => PreFxMode::TightBoost,
        };
        let cab_preset = match self.params.cab_preset.value() {
            CabChoice::Modern4x12 => CabPreset::ModernRhythm4x12,
            CabChoice::Open2x12 => CabPreset::CleanOpen2x12,
        };

        let mut offset = 0_usize;
        while offset < total {
            let n = (total - offset).min(PROCESS_BLOCK_SIZE);
            self.smoothers.step(&self.params, n, self.sample_rate);

            let p = RigParams {
                bypass,
                input_gain_db: if self.rig.is_calibrating() {
                    self.smoothers.input_gain_db
                } else {
                    self.smoothers.input_gain_db + self.rig.last_calib_gain_db
                },
                auto_hum,
                gate_amount: self.smoothers.gate_amount,
                semitones: st,
                prefx_mode,
                prefx_drive: self.smoothers.prefx_drive,
                amp: AmpParams {
                    archetype: arch,
                    quality: amp_quality,
                    gain: self.smoothers.gain,
                    bass: self.smoothers.bass,
                    mid: self.smoothers.mid,
                    treble: self.smoothers.treble,
                    master: self.smoothers.master,
                    resonance: self.smoothers.resonance,
                    presence: self.smoothers.presence,
                    output: self.smoothers.output,
                    tight: self.smoothers.tight,
                    clarity: self.smoothers.clarity,
                    semitones: st,
                },
                cab_preset,
                cab_bypass,
                impedance_depth: self.smoothers.impedance_depth,
                speaker_drive: self.smoothers.speaker_drive,
                room_mix: self.smoothers.room_mix,
            };
            self.rig.update_params(p);

            let in_slice = &in_mono[offset..offset + n];
            let l_slice = &mut out_l[offset..offset + n];
            let r_slice = &mut out_r[offset..offset + n];

            let mut blk_in_peak = 0.0_f32;
            for &s in in_slice {
                let a = s.abs();
                if a > blk_in_peak {
                    blk_in_peak = a;
                }
            }

            self.rig.process_block(in_slice, l_slice, r_slice);

            let mut blk_out_peak = 0.0_f32;
            for i in 0..n {
                l_slice[i] = l_slice[i].clamp(-1.0, 1.0);
                r_slice[i] = r_slice[i].clamp(-1.0, 1.0);
                let a = l_slice[i].abs().max(r_slice[i].abs());
                if a > blk_out_peak {
                    blk_out_peak = a;
                }
            }

            self.in_peak_env = blk_in_peak.max(self.in_peak_env * self.peak_decay_per_block);
            self.out_peak_env = blk_out_peak.max(self.out_peak_env * self.peak_decay_per_block);
            offset += n;
        }

        // Publish lock-free telemetry once per audio callback
        self.telemetry
            .hum_active
            .store(self.rig.hum_is_active(), Ordering::Relaxed);
        self.telemetry
            .hum_grid_hz
            .store(self.rig.hum_grid_hz().unwrap_or(0), Ordering::Relaxed);
        self.telemetry
            .gate_open
            .store(self.rig.gate_is_open(), Ordering::Relaxed);
        self.telemetry
            .calibrating
            .store(self.rig.is_calibrating(), Ordering::Relaxed);
        self.telemetry
            .latency_samples
            .store(self.rig.latency_samples(), Ordering::Relaxed);
        self.telemetry
            .in_peak_bits
            .store(self.in_peak_env.to_bits(), Ordering::Relaxed);
        self.telemetry
            .out_peak_bits
            .store(self.out_peak_env.to_bits(), Ordering::Relaxed);
        self.telemetry
            .calib_gain_bits
            .store(self.rig.last_calib_gain_db.to_bits(), Ordering::Relaxed);
        self.telemetry.calib_floor_bits.store(
            self.rig.gate.noise_floor_dbfs.to_bits(),
            Ordering::Relaxed,
        );
    }
}

// ============================================================================
// Device Enumeration & Audio Manager Loop
// ============================================================================

fn enumerate_asio_driver_names() -> Vec<String> {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        asio_host::enumerate_asio_drivers()
            .into_iter()
            .map(|e| e.name)
            .collect()
    }
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    {
        Vec::new()
    }
}

fn enumerate_host_devices() -> (Vec<String>, Vec<String>, Option<String>, Option<String>) {
    let host = cpal::default_host();
    let mut inputs = Vec::new();
    if let Ok(devs) = host.input_devices() {
        for d in devs {
            if let Ok(name) = d.name() {
                if !inputs.contains(&name) {
                    inputs.push(name);
                }
            }
        }
    }
    let mut outputs = Vec::new();
    if let Ok(devs) = host.output_devices() {
        for d in devs {
            if let Ok(name) = d.name() {
                if !outputs.contains(&name) {
                    outputs.push(name);
                }
            }
        }
    }
    let def_in = host.default_input_device().and_then(|d| d.name().ok());
    let def_out = host.default_output_device().and_then(|d| d.name().ok());
    (inputs, outputs, def_in, def_out)
}

#[allow(clippy::too_many_arguments)]
fn audio_manager_loop(
    cmd_rx: channel::Receiver<AudioCommand>,
    mut current_config: StandaloneAudioConfig,
    config_path: PathBuf,
    params: Arc<RigPluginParams>,
    telemetry: Arc<UiTelemetry>,
    snapshot: Arc<RwLock<AudioSnapshot>>,
    input_channel_atomic: Arc<AtomicU8>,
    raw_in_peak_bits: Arc<AtomicU32>,
    actual_out_block_frames: Arc<AtomicU32>,
    input_callbacks_seen: Arc<AtomicU64>,
    input_stream_failed: Arc<AtomicBool>,
    output_stream_failed: Arc<AtomicBool>,
) {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let mut active_asio: Option<ActiveAsioStream> = None;
    let asio_reset_requested = Arc::new(AtomicBool::new(false));

    let mut active_input_stream: Option<Stream> = None;
    let mut active_output_stream: Option<Stream> = None;

    let mut start_streams = |cfg: &StandaloneAudioConfig,
                             notice: Option<String>,
                             #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
                             asio_slot: &mut Option<ActiveAsioStream>| {
        // Tear down any previous streams cleanly before opening replacements
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            *asio_slot = None;
        }
        active_input_stream = None;
        active_output_stream = None;
        raw_in_peak_bits.store(0.0_f32.to_bits(), Ordering::Relaxed);
        actual_out_block_frames.store(0, Ordering::Relaxed);
        input_callbacks_seen.store(0, Ordering::Relaxed);
        input_stream_failed.store(false, Ordering::Relaxed);
        output_stream_failed.store(false, Ordering::Relaxed);
        asio_reset_requested.store(false, Ordering::Relaxed);

        input_channel_atomic.store(cfg.input_channel.as_u8(), Ordering::Relaxed);

        let (input_devices, output_devices, _def_in, default_output_name) =
            enumerate_host_devices();
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        let asio_entries: Vec<AsioDriverEntry> = asio_host::enumerate_asio_drivers();
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        let asio_drivers: Vec<String> = asio_entries.iter().map(|e| e.name.clone()).collect();
        #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
        let asio_drivers: Vec<String> = Vec::new();
        let asio_available = !asio_drivers.is_empty();

        // --- PATH A: Native Windows x64 ASIO (Ultra-Low Latency Full-Duplex) ---
        let mut asio_fallback_reason: Option<String> = None;
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        if cfg.driver_kind == AudioDriverKind::Asio {
            let chosen_entry = cfg
                .asio_driver
                .as_deref()
                .and_then(|wanted| asio_entries.iter().find(|e| e.name == wanted))
                .or_else(|| asio_entries.first());

            if let Some(entry) = chosen_entry {
                let p_clone = params.clone();
                let t_clone = telemetry.clone();
                match ActiveAsioStream::open(
                    entry,
                    cfg.sample_rate,
                    cfg.buffer_size,
                    cfg.asio_enable_input,
                    move |sr| StandaloneDspRunner::new(sr, p_clone, t_clone),
                    input_channel_atomic.clone(),
                    raw_in_peak_bits.clone(),
                    actual_out_block_frames.clone(),
                    input_callbacks_seen.clone(),
                    asio_reset_requested.clone(),
                ) {
                    Ok(stream) => {
                        let info = stream.info.clone();
                        actual_out_block_frames.store(info.buffer_size, Ordering::Relaxed);
                        let rt_lat = info.input_latency_samples + info.output_latency_samples;
                        let in_state = if cfg.asio_enable_input && info.total_in_channels > 0 {
                            InputStreamState::Active(info.driver_name.clone())
                        } else if !cfg.asio_enable_input {
                            InputStreamState::Disabled
                        } else {
                            InputStreamState::NoDevicesAvailable
                        };
                        let out_state = OutputStreamState::Active(info.driver_name.clone());
                        *asio_slot = Some(stream);

                        let mut snap = snapshot.write();
                        snap.config = cfg.clone();
                        snap.active_driver_kind = AudioDriverKind::Asio;
                        snap.asio_drivers = asio_drivers;
                        snap.asio_available = asio_available;
                        snap.input_devices = input_devices;
                        snap.output_devices = output_devices;
                        snap.default_output_name = default_output_name;
                        snap.input_state = in_state;
                        snap.output_state = out_state;
                        snap.active_sample_rate = info.sample_rate;
                        snap.active_input_sample_rate = info.sample_rate;
                        snap.active_input_channels = info.total_in_channels;
                        snap.active_output_channels = info.total_out_channels;
                        snap.reported_rt_latency_samples = rt_lat;
                        snap.last_notice = notice;
                        return;
                    }
                    Err(err) => {
                        asio_fallback_reason = Some(format!(
                            "ASIO unavailable ({err}) — fell back to WASAPI safely."
                        ));
                    }
                }
            } else {
                asio_fallback_reason =
                    Some("No ASIO driver installed — using WASAPI safely.".to_owned());
            }
        }

        // --- PATH B: WASAPI / CPAL Shared Low-Latency Engine (100% Crash-Proof) ---
        let host = cpal::default_host();

        let out_device_res: Result<(Device, String), OutputStreamState> = match &cfg.output_device {
            Some(wanted) => find_output_device(&host, wanted)
                .map(|d| (d, wanted.clone()))
                .or_else(|| {
                    host.default_output_device().map(|d| {
                        let actual = d.name().unwrap_or_else(|_| "Default Output".to_owned());
                        (d, actual)
                    })
                })
                .ok_or(OutputStreamState::NoDevicesAvailable),
            None => host
                .default_output_device()
                .map(|d| {
                    let actual = d.name().unwrap_or_else(|_| "Default Output".to_owned());
                    (d, actual)
                })
                .ok_or(OutputStreamState::NoDevicesAvailable),
        };

        let mut output_state = OutputStreamState::NoDevicesAvailable;
        let mut input_state = match &cfg.input_device {
            None => {
                if input_devices.is_empty() {
                    InputStreamState::NoDevicesAvailable
                } else {
                    InputStreamState::Disabled
                }
            }
            Some(name) => InputStreamState::MissingSaved(name.clone()),
        };
        let mut active_sr = cfg.sample_rate;
        let mut active_in_sr = cfg.sample_rate;
        let mut active_in_ch = 0_u16;
        let mut active_out_ch = 0_u16;
        let mut status_notice = asio_fallback_reason.or(notice);

        if let Ok((out_device, out_name)) = out_device_res {
            match select_output_config(&out_device, cfg.sample_rate, cfg.buffer_size) {
                Ok((out_cfg, out_fmt)) => {
                    active_sr = out_cfg.sample_rate.0;
                    active_out_ch = out_cfg.channels;
                    telemetry
                        .sample_rate_bits
                        .store((active_sr as f32).to_bits(), Ordering::Relaxed);

                    let mut input_rb_consumer: Option<rtrb::Consumer<f32>> = None;

                    match &cfg.input_device {
                        None => {
                            input_state = if input_devices.is_empty() {
                                InputStreamState::NoDevicesAvailable
                            } else {
                                InputStreamState::Disabled
                            };
                        }
                        Some(wanted_in) => {
                            if let Some(in_device) = find_input_device(&host, wanted_in) {
                                match select_input_config(&in_device, active_sr, cfg.buffer_size) {
                                    Ok((in_cfg, in_fmt)) => {
                                        let (prod, cons) =
                                            RingBuffer::<f32>::new(RING_CAPACITY_SAMPLES);
                                        let in_sr = in_cfg.sample_rate.0;
                                        let in_ch = in_cfg.channels;
                                        match open_input_stream_with_fallback(
                                            &in_device,
                                            in_cfg,
                                            in_fmt,
                                            active_sr,
                                            prod,
                                            input_channel_atomic.clone(),
                                            raw_in_peak_bits.clone(),
                                            input_callbacks_seen.clone(),
                                            input_stream_failed.clone(),
                                        ) {
                                            Ok(stream) => match stream.play() {
                                                Ok(()) => {
                                                    active_input_stream = Some(stream);
                                                    input_rb_consumer = Some(cons);
                                                    active_in_sr = in_sr;
                                                    active_in_ch = in_ch;
                                                    input_state =
                                                        InputStreamState::Active(wanted_in.clone());
                                                }
                                                Err(e) => {
                                                    input_state = InputStreamState::Error(format!(
                                                        "Failed to start '{wanted_in}': {e}"
                                                    ));
                                                }
                                            },
                                            Err(e) => {
                                                input_state = InputStreamState::Error(format!(
                                                    "Could not open '{wanted_in}': {e}"
                                                ));
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        input_state = InputStreamState::Error(format!(
                                            "No supported format on '{wanted_in}': {e}"
                                        ));
                                    }
                                }
                            } else {
                                input_state = InputStreamState::MissingSaved(wanted_in.clone());
                                status_notice = Some(format!(
                                    "Saved input '{wanted_in}' is offline — running without input."
                                ));
                            }
                        }
                    }

                    let runner =
                        StandaloneDspRunner::new(active_sr as f32, params.clone(), telemetry.clone());
                    // Tight low-latency ring cushion (Auto prefers minimum safe cushion = 64 smp!)
                    let target_cushion = match cfg.buffer_size {
                        BufferSizePref::Fixed(n) => (n as usize).clamp(32, 512),
                        BufferSizePref::Auto => 64,
                    };

                    match open_output_stream_with_fallback(
                        &out_device,
                        out_cfg,
                        out_fmt,
                        runner,
                        input_rb_consumer,
                        target_cushion,
                        actual_out_block_frames.clone(),
                        output_stream_failed.clone(),
                    ) {
                        Ok(stream) => match stream.play() {
                            Ok(()) => {
                                active_output_stream = Some(stream);
                                output_state = OutputStreamState::Active(out_name);
                            }
                            Err(e) => {
                                active_input_stream = None;
                                output_state = OutputStreamState::Error(format!(
                                    "Failed to start output: {e}"
                                ));
                            }
                        },
                        Err(e) => {
                            active_input_stream = None;
                            output_state =
                                OutputStreamState::Error(format!("Could not open output: {e}"));
                        }
                    }
                }
                Err(e) => {
                    output_state = OutputStreamState::Error(format!(
                        "No supported format on '{out_name}': {e}"
                    ));
                }
            }
        } else if let Err(err_state) = out_device_res {
            output_state = err_state;
        }

        let mut snap = snapshot.write();
        snap.config = cfg.clone();
        snap.active_driver_kind = AudioDriverKind::Wasapi;
        snap.asio_drivers = asio_drivers;
        snap.asio_available = asio_available;
        snap.input_devices = input_devices;
        snap.output_devices = output_devices;
        snap.default_output_name = default_output_name;
        snap.input_state = input_state;
        snap.output_state = output_state;
        snap.active_sample_rate = active_sr;
        snap.active_input_sample_rate = active_in_sr;
        snap.active_input_channels = active_in_ch;
        snap.active_output_channels = active_out_ch;
        snap.reported_rt_latency_samples = 0;
        snap.last_notice = status_notice;
    };

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    start_streams(&current_config, None, &mut active_asio);
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    start_streams(&current_config, None);

    loop {
        match cmd_rx.recv_timeout(Duration::from_millis(150)) {
            Ok(AudioCommand::ApplyConfig { config, persist }) => {
                current_config = config;
                let notice = if persist {
                    match save_config_to_path(&config_path, &current_config) {
                        Ok(()) => None,
                        Err(e) => Some(format!("Applied (could not save config: {e})")),
                    }
                } else {
                    None
                };
                #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
                start_streams(&current_config, notice, &mut active_asio);
                #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
                start_streams(&current_config, notice);
            }
            Ok(AudioCommand::RefreshDevices) => {
                #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
                start_streams(
                    &current_config,
                    Some("Refreshed audio devices.".to_owned()),
                    &mut active_asio,
                );
                #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
                start_streams(&current_config, Some("Refreshed audio devices.".to_owned()));
            }
            Ok(AudioCommand::OpenAsioControlPanel) => {
                #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
                if let Some(asio) = active_asio.as_ref() {
                    asio.open_control_panel();
                }
            }
            Ok(AudioCommand::Shutdown) | Err(channel::RecvTimeoutError::Disconnected) => {
                break;
            }
            Err(channel::RecvTimeoutError::Timeout) => {
                // Honor ASIO driver reset requests (e.g. user changed buffer size in Control Panel!)
                if asio_reset_requested.swap(false, Ordering::Relaxed) {
                    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
                    start_streams(
                        &current_config,
                        Some("ASIO driver settings updated — reconnected.".to_owned()),
                        &mut active_asio,
                    );
                    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
                    start_streams(
                        &current_config,
                        Some("ASIO driver settings updated — reconnected.".to_owned()),
                    );
                }
            }
        }
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    drop(active_asio);
    drop(active_input_stream);
    drop(active_output_stream);
}

fn find_input_device(host: &cpal::Host, name: &str) -> Option<Device> {
    host.input_devices()
        .ok()?
        .find(|d| d.name().map(|n| n == name).unwrap_or(false))
}

fn find_output_device(host: &cpal::Host, name: &str) -> Option<Device> {
    host.output_devices()
        .ok()?
        .find(|d| d.name().map(|n| n == name).unwrap_or(false))
}

fn pick_buffer_size_for_range(
    pref: BufferSizePref,
    supported: &SupportedBufferSize,
) -> BufferSize {
    match supported {
        SupportedBufferSize::Unknown => BufferSize::Default,
        SupportedBufferSize::Range { min, max } => match pref {
            BufferSizePref::Auto => {
                // Auto prefers the smallest safe hardware buffer size!
                let lowest_safe = (*min).max(64).min(*max);
                BufferSize::Fixed(lowest_safe)
            }
            BufferSizePref::Fixed(n) => BufferSize::Fixed(n.clamp(*min, *max)),
        },
    }
}

fn format_priority(fmt: SampleFormat) -> i32 {
    match fmt {
        SampleFormat::F32 => 40,
        SampleFormat::I32 => 30,
        SampleFormat::I16 => 20,
        SampleFormat::F64 => 15,
        _ => 5,
    }
}

fn select_output_config(
    device: &Device,
    desired_sr: u32,
    buf_pref: BufferSizePref,
) -> Result<(StreamConfig, SampleFormat), String> {
    let default_cfg = device
        .default_output_config()
        .map_err(|e| format!("default_output_config: {e}"))?;

    let chosen: SupportedStreamConfig = if let Ok(ranges) = device.supported_output_configs() {
        let mut best: Option<(i32, SupportedStreamConfig)> = None;
        for range in ranges {
            let sr = if desired_sr >= range.min_sample_rate().0
                && desired_sr <= range.max_sample_rate().0
            {
                desired_sr
            } else if 48_000 >= range.min_sample_rate().0 && 48_000 <= range.max_sample_rate().0 {
                48_000
            } else {
                default_cfg
                    .sample_rate()
                    .0
                    .clamp(range.min_sample_rate().0, range.max_sample_rate().0)
            };

            let mut score = format_priority(range.sample_format());
            if sr == desired_sr {
                score += 100;
            } else if sr == 48_000 {
                score += 60;
            }
            if range.channels() == 2 {
                score += 50;
            } else if range.channels() == 1 {
                score += 20;
            }
            let cand = range.with_sample_rate(SampleRate(sr));
            if best.as_ref().map(|(s, _)| score > *s).unwrap_or(true) {
                best = Some((score, cand));
            }
        }
        best.map(|(_, c)| c).unwrap_or(default_cfg)
    } else {
        default_cfg
    };

    let fmt = chosen.sample_format();
    let buf_size = pick_buffer_size_for_range(buf_pref, chosen.buffer_size());
    let mut cfg: StreamConfig = chosen.into();
    cfg.buffer_size = buf_size;
    Ok((cfg, fmt))
}

fn select_input_config(
    device: &Device,
    target_sr: u32,
    buf_pref: BufferSizePref,
) -> Result<(StreamConfig, SampleFormat), String> {
    let default_cfg = device
        .default_input_config()
        .map_err(|e| format!("default_input_config: {e}"))?;

    let chosen: SupportedStreamConfig = if let Ok(ranges) = device.supported_input_configs() {
        let mut best: Option<(i32, SupportedStreamConfig)> = None;
        for range in ranges {
            let sr = if target_sr >= range.min_sample_rate().0
                && target_sr <= range.max_sample_rate().0
            {
                target_sr
            } else {
                default_cfg
                    .sample_rate()
                    .0
                    .clamp(range.min_sample_rate().0, range.max_sample_rate().0)
            };

            let mut score = format_priority(range.sample_format());
            if sr == target_sr {
                score += 120;
            }
            if range.channels() == 1 || range.channels() == 2 {
                score += 40;
            }
            let cand = range.with_sample_rate(SampleRate(sr));
            if best.as_ref().map(|(s, _)| score > *s).unwrap_or(true) {
                best = Some((score, cand));
            }
        }
        best.map(|(_, c)| c).unwrap_or(default_cfg)
    } else {
        default_cfg
    };

    let fmt = chosen.sample_format();
    let buf_size = pick_buffer_size_for_range(buf_pref, chosen.buffer_size());
    let mut cfg: StreamConfig = chosen.into();
    cfg.buffer_size = buf_size;
    Ok((cfg, fmt))
}

#[inline]
pub fn extract_mono_frame<T: Sample>(frame: &[T], mode: InputChannelMode) -> f32
where
    f32: FromSample<T>,
{
    match frame.len() {
        0 => 0.0,
        1 => f32::from_sample_(frame[0]),
        _ => match mode {
            InputChannelMode::Ch1 => f32::from_sample_(frame[0]),
            InputChannelMode::Ch2 => f32::from_sample_(frame[1]),
            InputChannelMode::SumLR => {
                0.5 * (f32::from_sample_(frame[0]) + f32::from_sample_(frame[1]))
            }
        },
    }
}

pub struct LinearInputResampler {
    ratio: f64,
    phase: f64,
    prev: f32,
    initialized: bool,
}

impl LinearInputResampler {
    pub fn new(in_sr: u32, out_sr: u32) -> Self {
        let ratio = if out_sr > 0 && in_sr > 0 {
            in_sr as f64 / out_sr as f64
        } else {
            1.0
        };
        Self {
            ratio,
            phase: 0.0,
            prev: 0.0,
            initialized: false,
        }
    }

    #[inline]
    pub fn push_sample(&mut self, sample: f32, mut emit: impl FnMut(f32)) {
        if !self.initialized {
            self.prev = sample;
            self.initialized = true;
            emit(sample);
            return;
        }
        if (self.ratio - 1.0).abs() < 1e-6 {
            emit(sample);
            self.prev = sample;
            return;
        }
        while self.phase <= 1.0 {
            let t = self.phase as f32;
            let y = self.prev + (sample - self.prev) * t;
            emit(y);
            self.phase += self.ratio;
        }
        self.phase -= 1.0;
        self.prev = sample;
    }
}

#[allow(clippy::too_many_arguments)]
fn open_input_stream_with_fallback(
    device: &Device,
    cfg: StreamConfig,
    fmt: SampleFormat,
    out_sr: u32,
    producer: rtrb::Producer<f32>,
    in_ch_mode: Arc<AtomicU8>,
    raw_in_peak_bits: Arc<AtomicU32>,
    in_callbacks_seen: Arc<AtomicU64>,
    in_failed: Arc<AtomicBool>,
) -> Result<Stream, String> {
    let shared_prod = Arc::new(parking_lot::Mutex::new(Some(producer)));

    let try_open = |c: &StreamConfig| -> Result<Stream, String> {
        let channels = (c.channels as usize).max(1);
        let in_sr = c.sample_rate.0;
        let peak_decay = (-1.0_f32 / (0.120 * (in_sr.max(1) as f32))).exp();
        let prod = shared_prod
            .lock()
            .take()
            .ok_or_else(|| "ring producer unavailable".to_owned())?;

        let build_res = match fmt {
            SampleFormat::F32 => build_typed_input_stream_recoverable::<f32>(
                device, c, channels, in_sr, out_sr, peak_decay, prod,
                in_ch_mode.clone(), raw_in_peak_bits.clone(), in_callbacks_seen.clone(), in_failed.clone(),
            ),
            SampleFormat::I16 => build_typed_input_stream_recoverable::<i16>(
                device, c, channels, in_sr, out_sr, peak_decay, prod,
                in_ch_mode.clone(), raw_in_peak_bits.clone(), in_callbacks_seen.clone(), in_failed.clone(),
            ),
            SampleFormat::I32 => build_typed_input_stream_recoverable::<i32>(
                device, c, channels, in_sr, out_sr, peak_decay, prod,
                in_ch_mode.clone(), raw_in_peak_bits.clone(), in_callbacks_seen.clone(), in_failed.clone(),
            ),
            SampleFormat::U16 => build_typed_input_stream_recoverable::<u16>(
                device, c, channels, in_sr, out_sr, peak_decay, prod,
                in_ch_mode.clone(), raw_in_peak_bits.clone(), in_callbacks_seen.clone(), in_failed.clone(),
            ),
            SampleFormat::F64 => build_typed_input_stream_recoverable::<f64>(
                device, c, channels, in_sr, out_sr, peak_decay, prod,
                in_ch_mode.clone(), raw_in_peak_bits.clone(), in_callbacks_seen.clone(), in_failed.clone(),
            ),
            other => Err((format!("Unsupported input sample format: {other:?}"), prod)),
        };

        match build_res {
            Ok(s) => Ok(s),
            Err((e, returned_prod)) => {
                *shared_prod.lock() = Some(returned_prod);
                Err(e)
            }
        }
    };

    match try_open(&cfg) {
        Ok(s) => Ok(s),
        Err(first_err) => {
            if !matches!(cfg.buffer_size, BufferSize::Default) {
                let mut fallback_cfg = cfg;
                fallback_cfg.buffer_size = BufferSize::Default;
                try_open(&fallback_cfg)
                    .map_err(|e2| format!("{first_err}; default fallback: {e2}"))
            } else {
                Err(first_err)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_typed_input_stream_recoverable<T>(
    device: &Device,
    cfg: &StreamConfig,
    channels: usize,
    in_sr: u32,
    out_sr: u32,
    peak_decay: f32,
    producer: rtrb::Producer<f32>,
    in_ch_mode: Arc<AtomicU8>,
    raw_in_peak_bits: Arc<AtomicU32>,
    in_callbacks_seen: Arc<AtomicU64>,
    in_failed: Arc<AtomicBool>,
) -> Result<Stream, (String, rtrb::Producer<f32>)>
where
    T: cpal::SizedSample,
    f32: FromSample<T>,
{
    let slot = Arc::new(parking_lot::Mutex::new(Some(producer)));
    let cb_slot = slot.clone();
    let mut resampler = LinearInputResampler::new(in_sr, out_sr);
    let mut peak_env = 0.0_f32;
    let err_flag = in_failed;

    let stream_res = device.build_input_stream(
        cfg,
        move |data: &[T], _info| {
            in_callbacks_seen.fetch_add(1, Ordering::Relaxed);
            if let Some(mut guard) = cb_slot.try_lock() {
                if let Some(prod) = guard.as_mut() {
                    let mode = InputChannelMode::from_u8(in_ch_mode.load(Ordering::Relaxed));
                    let frames = data.len() / channels;
                    for f in 0..frames {
                        let frame = &data[f * channels..(f + 1) * channels];
                        let s = extract_mono_frame(frame, mode);
                        let a = s.abs();
                        peak_env = a.max(peak_env * peak_decay);
                        resampler.push_sample(s, |out_s| {
                            let _ = prod.push(out_s);
                        });
                    }
                    raw_in_peak_bits.store(peak_env.to_bits(), Ordering::Relaxed);
                }
            }
        },
        move |_err| {
            err_flag.store(true, Ordering::Relaxed);
        },
        None,
    );

    match stream_res {
        Ok(s) => Ok(s),
        Err(e) => {
            let recovered = slot
                .lock()
                .take()
                .expect("producer slot still intact after build_input_stream Err");
            Err((format!("{e}"), recovered))
        }
    }
}

struct WasapiOutputState {
    runner: StandaloneDspRunner,
    input_consumer: Option<rtrb::Consumer<f32>>,
    target_cushion: usize,
    actual_out_block_frames: Arc<AtomicU32>,
}

impl WasapiOutputState {
    fn process_output<T>(&mut self, data: &mut [T], out_channels: usize)
    where
        T: cpal::SizedSample + FromSample<f32>,
    {
        if out_channels == 0 || data.is_empty() {
            return;
        }
        let total_frames = data.len() / out_channels;
        if total_frames == 0 {
            return;
        }
        self.actual_out_block_frames
            .store(total_frames as u32, Ordering::Relaxed);

        // Tight drift/burst guard: keep WASAPI ring-buffer latency minimal!
        if let Some(cons) = self.input_consumer.as_mut() {
            let cushion = self.target_cushion.min(total_frames).max(32);
            let max_allowed = total_frames.saturating_add(cushion).saturating_add(128);
            let avail = cons.slots();
            if avail > max_allowed {
                let to_drop = avail - cushion;
                for _ in 0..to_drop {
                    if cons.pop().is_err() {
                        break;
                    }
                }
            }
        }

        let mut in_mono = [0.0_f32; PROCESS_BLOCK_SIZE];
        let mut out_l = [0.0_f32; PROCESS_BLOCK_SIZE];
        let mut out_r = [0.0_f32; PROCESS_BLOCK_SIZE];

        let mut offset = 0_usize;
        while offset < total_frames {
            let n = (total_frames - offset).min(PROCESS_BLOCK_SIZE);
            match self.input_consumer.as_mut() {
                Some(cons) => {
                    for s in in_mono.iter_mut().take(n) {
                        *s = cons.pop().unwrap_or(0.0);
                    }
                }
                None => {
                    in_mono[..n].fill(0.0);
                }
            }

            self.runner
                .process_mono_to_stereo(&in_mono[..n], &mut out_l[..n], &mut out_r[..n]);

            for i in 0..n {
                let l = out_l[i];
                let r = out_r[i];
                let base = (offset + i) * out_channels;
                if out_channels == 1 {
                    data[base] = T::from_sample_(0.5 * (l + r));
                } else {
                    data[base] = T::from_sample_(l);
                    data[base + 1] = T::from_sample_(r);
                    for extra in 2..out_channels {
                        data[base + extra] = T::from_sample_(0.0_f32);
                    }
                }
            }
            offset += n;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn open_output_stream_with_fallback(
    device: &Device,
    cfg: StreamConfig,
    fmt: SampleFormat,
    runner: StandaloneDspRunner,
    input_consumer: Option<rtrb::Consumer<f32>>,
    target_cushion: usize,
    actual_out_block_frames: Arc<AtomicU32>,
    out_failed: Arc<AtomicBool>,
) -> Result<Stream, String> {
    let engine = WasapiOutputState {
        runner,
        input_consumer,
        target_cushion,
        actual_out_block_frames,
    };

    let shared_eng = Arc::new(parking_lot::Mutex::new(Some(engine)));
    let try_build = |c: &StreamConfig| -> Result<Stream, String> {
        let eng = shared_eng
            .lock()
            .take()
            .ok_or_else(|| "engine unavailable".to_owned())?;
        let out_channels = (c.channels as usize).max(1);
        let res = match fmt {
            SampleFormat::F32 => build_typed_output_stream_recoverable::<f32>(
                device, c, out_channels, eng, out_failed.clone(),
            ),
            SampleFormat::I16 => build_typed_output_stream_recoverable::<i16>(
                device, c, out_channels, eng, out_failed.clone(),
            ),
            SampleFormat::I32 => build_typed_output_stream_recoverable::<i32>(
                device, c, out_channels, eng, out_failed.clone(),
            ),
            SampleFormat::U16 => build_typed_output_stream_recoverable::<u16>(
                device, c, out_channels, eng, out_failed.clone(),
            ),
            SampleFormat::F64 => build_typed_output_stream_recoverable::<f64>(
                device, c, out_channels, eng, out_failed.clone(),
            ),
            other => Err((format!("Unsupported output sample format: {other:?}"), eng)),
        };
        match res {
            Ok(s) => Ok(s),
            Err((err, returned_eng)) => {
                *shared_eng.lock() = Some(returned_eng);
                Err(err)
            }
        }
    };

    match try_build(&cfg) {
        Ok(stream) => Ok(stream),
        Err(first_err) => {
            if !matches!(cfg.buffer_size, BufferSize::Default) {
                let mut fallback_cfg = cfg;
                fallback_cfg.buffer_size = BufferSize::Default;
                try_build(&fallback_cfg)
                    .map_err(|e2| format!("{first_err}; default fallback: {e2}"))
            } else {
                Err(first_err)
            }
        }
    }
}

fn build_typed_output_stream_recoverable<T>(
    device: &Device,
    cfg: &StreamConfig,
    out_channels: usize,
    engine: WasapiOutputState,
    out_failed: Arc<AtomicBool>,
) -> Result<Stream, (String, WasapiOutputState)>
where
    T: cpal::SizedSample + FromSample<f32>,
{
    let slot = Arc::new(parking_lot::Mutex::new(Some(engine)));
    let cb_slot = slot.clone();
    let res = device.build_output_stream(
        cfg,
        move |data: &mut [T], _info| {
            if let Some(mut guard) = cb_slot.try_lock() {
                if let Some(eng) = guard.as_mut() {
                    eng.process_output(data, out_channels);
                }
            }
        },
        move |_err| {
            out_failed.store(true, Ordering::Relaxed);
        },
        None,
    );

    match res {
        Ok(stream) => Ok(stream),
        Err(e) => {
            let recovered = slot
                .lock()
                .take()
                .expect("engine slot still intact after build_output_stream Err");
            Err((format!("{e}"), recovered))
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_persistence_roundtrip_and_corrupt_fallback() {
        let dir = std::env::temp_dir().join("cleanroom_rig_audio_cfg_test");
        let path = dir.join("standalone_audio.json");
        let _ = std::fs::remove_file(&path);

        assert!(load_config_from_path(&path).is_none());

        let cfg = StandaloneAudioConfig {
            driver_kind: AudioDriverKind::Asio,
            asio_driver: Some("MiniFuse ASIO Driver".to_owned()),
            asio_enable_input: true,
            input_device: Some("Input 1 (2- Minifuse 1)".to_owned()),
            input_channel: InputChannelMode::Ch1,
            output_device: Some("Main 1/2 (2- Minifuse 1)".to_owned()),
            sample_rate: 48_000,
            buffer_size: BufferSizePref::Fixed(64),
        };
        save_config_to_path(&path, &cfg).expect("save audio config");
        let loaded = load_config_from_path(&path).expect("reload audio config");
        assert_eq!(loaded, cfg);

        std::fs::write(&path, "{ not valid json !!!").expect("write corrupt");
        assert!(load_config_from_path(&path).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_smart_initial_config_prefers_minifuse_asio_and_handles_empty() {
        let asio = vec![
            "MiniFuse ASIO Driver".to_owned(),
            "ASIO4ALL v2".to_owned(),
            "FL Studio ASIO".to_owned(),
        ];
        let inputs = vec![
            "Microphone (HyperX QuadCast)".to_owned(),
            "Input 1 (2- Minifuse 1)".to_owned(),
            "Loopback Main 7/8 (2- Minifuse 1)".to_owned(),
        ];
        let cfg = smart_initial_config(
            &asio,
            &inputs,
            Some("Microphone (HyperX QuadCast)"),
            Some("Main 1/2 (2- Minifuse 1)"),
        );
        assert_eq!(cfg.driver_kind, AudioDriverKind::Asio);
        assert_eq!(cfg.asio_driver.as_deref(), Some("MiniFuse ASIO Driver"));
        assert_eq!(cfg.input_device.as_deref(), Some("Input 1 (2- Minifuse 1)"));

        // Zero ASIO & zero input devices -> safely Wasapi + None, zero crash
        let empty = smart_initial_config(&[], &[], None, Some("Speakers"));
        assert_eq!(empty.driver_kind, AudioDriverKind::Wasapi);
        assert_eq!(empty.input_device, None);
    }

    #[test]
    fn test_extract_mono_frame_modes_and_bounds() {
        assert_eq!(extract_mono_frame::<f32>(&[], InputChannelMode::Ch1), 0.0);
        assert_eq!(extract_mono_frame(&[0.75_f32], InputChannelMode::Ch2), 0.75);
        assert_eq!(
            extract_mono_frame(&[0.8_f32, -0.2_f32], InputChannelMode::Ch1),
            0.8
        );
        assert_eq!(
            extract_mono_frame(&[0.8_f32, -0.2_f32], InputChannelMode::Ch2),
            -0.2
        );
        assert!(
            (extract_mono_frame(&[0.8_f32, -0.2_f32], InputChannelMode::SumLR) - 0.3).abs() < 1e-6
        );
    }

    #[test]
    fn test_output_engine_handles_odd_wasapi_1056_buffer_with_no_input() {
        let params = Arc::new(RigPluginParams::default());
        let telemetry = Arc::new(UiTelemetry::default());
        let runner = StandaloneDspRunner::new(48_000.0, params, telemetry);
        let actual_blk = Arc::new(AtomicU32::new(0));

        let mut engine = WasapiOutputState {
            runner,
            input_consumer: None,
            target_cushion: 64,
            actual_out_block_frames: actual_blk.clone(),
        };

        let mut stereo_buf = vec![0.0_f32; 1056 * 2];
        engine.process_output(&mut stereo_buf, 2);
        assert_eq!(actual_blk.load(Ordering::Relaxed), 1056);
        assert!(stereo_buf.iter().all(|s| s.is_finite()));

        let mut odd_buf = vec![0.0_f32; 17 * 2];
        engine.process_output(&mut odd_buf, 2);
        assert_eq!(actual_blk.load(Ordering::Relaxed), 17);
    }

    #[test]
    fn test_linear_resampler_passthrough_and_ratio() {
        let mut r_same = LinearInputResampler::new(48_000, 48_000);
        let mut out = Vec::new();
        for i in 0..10 {
            r_same.push_sample(i as f32, |s| out.push(s));
        }
        assert_eq!(out.len(), 10);
        assert_eq!(out[9], 9.0);

        let mut r_up = LinearInputResampler::new(44_100, 48_000);
        let mut up_out = Vec::new();
        for _ in 0..441 {
            r_up.push_sample(0.5, |s| up_out.push(s));
        }
        assert!((up_out.len() as i32 - 480).abs() <= 2);
    }

    #[test]
    fn test_live_standalone_controller_asio_and_missing_input_never_crash() {
        let dir = std::env::temp_dir().join("cleanroom_rig_live_ctrl_test2");
        let _ = std::fs::remove_dir_all(&dir);
        let cfg_path = dir.join("standalone_audio.json");

        // 1. Test missing WASAPI input -> never crashes & preserves saved device
        let missing_cfg = StandaloneAudioConfig {
            driver_kind: AudioDriverKind::Wasapi,
            asio_driver: None,
            asio_enable_input: true,
            input_device: Some("Unplugged Phantom Interface 9000".to_owned()),
            input_channel: InputChannelMode::Ch1,
            output_device: None,
            sample_rate: 48_000,
            buffer_size: BufferSizePref::Auto,
        };
        save_config_to_path(&cfg_path, &missing_cfg).expect("seed missing config");

        let params = Arc::new(RigPluginParams::default());
        let telemetry = Arc::new(UiTelemetry::default());
        let ctrl = StandaloneAudioController::start_with_config_path(
            params,
            telemetry,
            cfg_path.clone(),
        );
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut snap = ctrl.snapshot();
        while std::time::Instant::now() < deadline {
            snap = ctrl.snapshot();
            if matches!(snap.output_state, OutputStreamState::Active(_))
                || snap.output_devices.is_empty()
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert_eq!(
            snap.input_state,
            InputStreamState::MissingSaved("Unplugged Phantom Interface 9000".to_owned())
        );

        // 2. If native MiniFuse ASIO is installed on this host, test live ASIO open @ 64 smp!
        if snap.asio_drivers.iter().any(|d| d.contains("MiniFuse")) {
            ctrl.set_asio_driver(Some("MiniFuse ASIO Driver".to_owned()));
            let d2 = std::time::Instant::now() + Duration::from_secs(5);
            while std::time::Instant::now() < d2 {
                snap = ctrl.snapshot();
                if snap.active_driver_kind == AudioDriverKind::Asio
                    && matches!(snap.output_state, OutputStreamState::Active(_))
                {
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            std::thread::sleep(Duration::from_millis(120));
            eprintln!(
                "LIVE ASIO CHECK: active={:?}, out={:?}, in={:?}, sr={}, blk={}, rt_lat={} smp ({:.2} ms), cbs={}",
                snap.active_driver_kind,
                snap.output_state,
                snap.input_state,
                snap.active_sample_rate,
                ctrl.actual_output_block_frames(),
                snap.reported_rt_latency_samples,
                snap.reported_rt_latency_samples as f32 * 1000.0 / snap.active_sample_rate.max(1) as f32,
                ctrl.input_callbacks_seen()
            );
            assert_eq!(snap.active_driver_kind, AudioDriverKind::Asio);
            assert!(ctrl.input_callbacks_seen() > 0, "ASIO callbacks must be firing live!");
        }

        // 3. Explicitly switch to WASAPI None (No Input) -> persists cleanly, zero crash
        ctrl.set_input_device(None);
        let d3 = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < d3 {
            snap = ctrl.snapshot();
            if snap.active_driver_kind == AudioDriverKind::Wasapi
                && matches!(
                    snap.input_state,
                    InputStreamState::Disabled | InputStreamState::NoDevicesAvailable
                )
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(matches!(
            snap.input_state,
            InputStreamState::Disabled | InputStreamState::NoDevicesAvailable
        ));
        ctrl.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
