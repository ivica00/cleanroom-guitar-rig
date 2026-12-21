//! `rig_audio`: Crash-proof, persistent ultra-low-latency Multi-Platform Standalone Audio Engine.
//!
//! Supported real-time backends:
//! - **Windows x64:** Native hardware COM **ASIO** (`backend_asio`) + WASAPI (`cpal`) fallback
//! - **macOS (Apple Silicon & Intel):** Low-latency **CoreAudio** (`cpal`) + QoS elevation
//! - **Linux Desktop & Raspberry Pi 5:**
//!   - **PipeWire / JACK** synchronous full-duplex (`backend_jack`, `--features jack-backend`)
//!   - **ALSA Direct `hw:X,0`** full-duplex (`backend_alsa`) with `SCHED_FIFO` RT thread
//!   - **ALSA Shared** (`cpal`) fallback
//! - **Android (`arm64-v8a`):** Native **Oboe / AAudio** (`backend_android`) with
//!   `PerformanceMode::LowLatency`, `SharingMode::Exclusive`, and `InputPreset::Unprocessed`.

#[cfg(target_os = "linux")]
pub mod backend_alsa;
#[cfg(target_os = "android")]
pub mod backend_android;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub mod backend_asio;
#[cfg(all(target_os = "linux", feature = "jack-backend"))]
pub mod backend_jack;
#[cfg(feature = "midi")]
pub mod midi;
pub mod ring_bridge;
pub mod rt_prio;
pub mod runner;

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use crate::backend_asio::{ActiveAsioStream, AsioDriverEntry};
use crate::runner::StandaloneDspRunner;
#[cfg(not(target_os = "android"))]
use crate::runner::PROCESS_BLOCK_SIZE;

#[cfg(not(target_os = "android"))]
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
#[cfg(not(target_os = "android"))]
use cpal::{
    BufferSize, Device, FromSample, Sample, SampleFormat, SampleRate, Stream, StreamConfig,
    SupportedBufferSize, SupportedStreamConfig,
};

use crossbeam::channel::{self, Sender};
use parking_lot::RwLock;
use rig_state::{
    default_audio_config_path, AtomicRigParams, AudioControllerBridge, AudioDriverKind,
    AudioSnapshot, BufferSizePref, InputChannelMode, InputStreamState, OutputStreamState,
    StandaloneAudioConfig, UiTelemetry,
};
#[cfg(not(target_os = "android"))]
use rtrb::RingBuffer;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[cfg(not(target_os = "android"))]
const RING_CAPACITY_SAMPLES: usize = 16_384;

enum AudioCommand {
    ApplyConfig {
        config: StandaloneAudioConfig,
        persist: bool,
    },
    RefreshDevices,
    OpenAsioControlPanel,
    Shutdown,
}

/// Shared, thread-safe controller connecting Standalone UI / CLI / Web Remote to the
/// background Audio Manager thread across Windows, macOS, Linux, Raspberry Pi 5, and Android.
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
    /// Start the background audio manager using the platform-appropriate persistent config path.
    pub fn start(params: Arc<AtomicRigParams>, telemetry: Arc<UiTelemetry>) -> Arc<Self> {
        Self::start_with_config_path(params, telemetry, default_audio_config_path())
    }

    /// Start the background audio manager with an explicit config path (for tests or `--config`).
    pub fn start_with_config_path(
        params: Arc<AtomicRigParams>,
        telemetry: Arc<UiTelemetry>,
        config_path: PathBuf,
    ) -> Arc<Self> {
        let (input_devices, output_devices, default_input_name, default_output_name) =
            enumerate_host_devices();
        let asio_drivers = enumerate_duplex_driver_names();
        let asio_available = !asio_drivers.is_empty();
        let available_drivers = available_drivers_for_platform(asio_available);

        let (initial_config, had_saved_file) = match load_config_from_path(&config_path) {
            Some(cfg) => (cfg, true),
            None => {
                let smart = smart_initial_config(
                    &asio_drivers,
                    &input_devices,
                    default_input_name.as_deref(),
                    default_output_name.as_deref(),
                );
                if smart.asio_driver.is_some()
                    || smart.input_device.is_some()
                    || matches!(
                        smart.driver_kind,
                        AudioDriverKind::JackPipeWire | AudioDriverKind::AndroidOboe
                    )
                {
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
            AudioDriverKind::Asio => {
                match (&initial_config.asio_driver, initial_config.asio_enable_input) {
                    (Some(drv), true) if asio_drivers.iter().any(|d| d == drv) => {
                        InputStreamState::Active(drv.clone())
                    }
                    (Some(drv), true) => InputStreamState::MissingSaved(drv.clone()),
                    _ => InputStreamState::Disabled,
                }
            }
            AudioDriverKind::JackPipeWire | AudioDriverKind::AlsaDirect => {
                if initial_config.asio_enable_input {
                    InputStreamState::Active(initial_config.driver_kind.label().to_owned())
                } else {
                    InputStreamState::Disabled
                }
            }
            AudioDriverKind::AndroidOboe | AudioDriverKind::AndroidOboeDirect => {
                InputStreamState::Active("AAudio".to_owned())
            }
            AudioDriverKind::CoreAudio | AudioDriverKind::CpalShared => {
                match &initial_config.input_device {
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
                }
            }
        };

        let initial_snapshot = AudioSnapshot {
            config: initial_config.clone(),
            active_driver_kind: initial_config.driver_kind,
            available_drivers,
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
            rt_priority_active: false,
            exclusive_mode_active: false,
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
            if kind == AudioDriverKind::AlsaDirect && c.asio_driver.is_none() {
                c.asio_driver = snap.asio_drivers.first().cloned();
            }
            c
        };
        if matches!(
            cfg.driver_kind,
            AudioDriverKind::CpalShared | AudioDriverKind::CoreAudio
        ) && cfg.input_device.is_none()
        {
            let snap = self.snapshot.read();
            cfg.input_device = smart_cpal_input(
                &snap.input_devices,
                None,
                snap.default_output_name.as_deref(),
            );
        }
        let _ = self.cmd_tx.try_send(AudioCommand::ApplyConfig {
            config: cfg,
            persist: true,
        });
    }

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

    pub fn set_asio_enable_input(&self, enable: bool) {
        let mut cfg = self.snapshot.read().config.clone();
        #[cfg(target_os = "android")]
        {
            if enable && cfg.asio_enable_input && cfg.input_device.is_none() {
                return;
            }
            cfg.asio_enable_input = enable;
            if enable {
                // Re-enable Auto USB-C Priority routing on Android
                cfg.input_device = None;
            }
            let _ = self.cmd_tx.try_send(AudioCommand::ApplyConfig {
                config: cfg,
                persist: true,
            });
            return;
        }
        #[cfg(not(target_os = "android"))]
        {
            if cfg.asio_enable_input == enable {
                return;
            }
            cfg.asio_enable_input = enable;
            let _ = self.cmd_tx.try_send(AudioCommand::ApplyConfig {
                config: cfg,
                persist: true,
            });
        }
    }

    pub fn open_asio_control_panel(&self) {
        let _ = self.cmd_tx.try_send(AudioCommand::OpenAsioControlPanel);
    }

    pub fn set_input_device(&self, device_name: Option<String>) {
        let mut cfg = self.snapshot.read().config.clone();
        let want_enable = device_name.is_some();
        if cfg.input_device == device_name
            && cfg.asio_enable_input == want_enable
            && !matches!(
                cfg.driver_kind,
                AudioDriverKind::Asio | AudioDriverKind::JackPipeWire
            )
        {
            return;
        }
        if cfg.driver_kind == AudioDriverKind::Asio {
            cfg.driver_kind = AudioDriverKind::CpalShared;
        }
        cfg.asio_enable_input = want_enable;
        cfg.input_device = device_name;
        let _ = self.cmd_tx.try_send(AudioCommand::ApplyConfig {
            config: cfg,
            persist: true,
        });
    }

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

impl AudioControllerBridge for StandaloneAudioController {
    fn snapshot(&self) -> AudioSnapshot {
        StandaloneAudioController::snapshot(self)
    }
    fn raw_input_peak(&self) -> f32 {
        StandaloneAudioController::raw_input_peak(self)
    }
    fn actual_output_block_frames(&self) -> u32 {
        StandaloneAudioController::actual_output_block_frames(self)
    }
    fn set_driver_kind(&self, kind: AudioDriverKind) {
        StandaloneAudioController::set_driver_kind(self, kind);
    }
    fn set_asio_driver(&self, driver_name: Option<String>) {
        StandaloneAudioController::set_asio_driver(self, driver_name);
    }
    fn set_asio_enable_input(&self, enable: bool) {
        StandaloneAudioController::set_asio_enable_input(self, enable);
    }
    fn open_asio_control_panel(&self) {
        StandaloneAudioController::open_asio_control_panel(self);
    }
    fn set_input_device(&self, device_name: Option<String>) {
        StandaloneAudioController::set_input_device(self, device_name);
    }
    fn set_input_channel(&self, mode: InputChannelMode) {
        StandaloneAudioController::set_input_channel(self, mode);
    }
    fn set_output_device(&self, device_name: Option<String>) {
        StandaloneAudioController::set_output_device(self, device_name);
    }
    fn set_sample_rate(&self, sample_rate: u32) {
        StandaloneAudioController::set_sample_rate(self, sample_rate);
    }
    fn set_buffer_size(&self, pref: BufferSizePref) {
        StandaloneAudioController::set_buffer_size(self, pref);
    }
    fn refresh_devices(&self) {
        StandaloneAudioController::refresh_devices(self);
    }
}

// ============================================================================
// Persistent Config & Smart Device Detection Helpers
// ============================================================================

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

fn available_drivers_for_platform(asio_available: bool) -> Vec<AudioDriverKind> {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        if asio_available {
            vec![AudioDriverKind::Asio, AudioDriverKind::CpalShared]
        } else {
            vec![AudioDriverKind::CpalShared]
        }
    }
    #[cfg(target_os = "macos")]
    {
        let _ = asio_available;
        vec![AudioDriverKind::CoreAudio]
    }
    #[cfg(target_os = "linux")]
    {
        let _ = asio_available;
        #[cfg(feature = "jack-backend")]
        {
            vec![
                AudioDriverKind::JackPipeWire,
                AudioDriverKind::AlsaDirect,
                AudioDriverKind::CpalShared,
            ]
        }
        #[cfg(not(feature = "jack-backend"))]
        {
            vec![AudioDriverKind::AlsaDirect, AudioDriverKind::CpalShared]
        }
    }
    #[cfg(target_os = "android")]
    {
        let _ = asio_available;
        vec![
            AudioDriverKind::AndroidOboe,
            AudioDriverKind::AndroidOboeDirect,
            AudioDriverKind::CpalShared,
        ]
    }
    #[cfg(not(any(
        all(target_os = "windows", target_arch = "x86_64"),
        target_os = "macos",
        target_os = "linux",
        target_os = "android"
    )))]
    {
        let _ = asio_available;
        vec![AudioDriverKind::CpalShared]
    }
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
    if low.starts_with("input 1")
        || low.contains("inst")
        || low.contains("hi-z")
        || low.contains("minifuse")
        || low.contains("scarlett")
        || low.contains("volt")
        || low.contains("pisound")
        || low.contains("hifiberry")
        || low.contains("usb audio")
    {
        score += 120;
    } else if low.starts_with("input") || low.contains("in 1") || low.contains("analog") {
        score += 90;
    } else if low.contains("line") {
        score += 40;
    }
    if low.contains("loopback") || low.contains("stereo mix") || low.contains("what u hear") {
        score -= 180;
    }
    if low.contains("virtual") || low.starts_with("mix ") || low.contains("monitor") {
        score -= 90;
    }
    if low.contains("webcam") || low.contains("headset") || low.contains("hands-free") {
        score -= 100;
    }
    score
}

fn smart_cpal_input(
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

#[cfg(not(any(target_os = "android", target_os = "macos", target_os = "linux")))]
fn is_dedicated_hardware_asio(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    !low.contains("asio4all")
        && !low.contains("fl studio")
        && !low.contains("realtek")
        && !low.contains("generic")
}

/// Choose the lowest-latency sensible first-launch configuration for the active OS.
pub fn smart_initial_config(
    duplex_drivers: &[String],
    input_devices: &[String],
    default_input_name: Option<&str>,
    default_output_name: Option<&str>,
) -> StandaloneAudioConfig {
    let mut cfg = StandaloneAudioConfig::default();
    cfg.input_device = smart_cpal_input(input_devices, default_input_name, default_output_name);

    #[cfg(target_os = "android")]
    {
        let _ = duplex_drivers;
        cfg.driver_kind = AudioDriverKind::AndroidOboe;
        // Leave `input_device = None` with `asio_enable_input = true` so plugging in a USB-C
        // interface (e.g. MiniFuse 1) automatically takes priority without manual re-selection!
        cfg.input_device = None;
        cfg.asio_enable_input = true;
        return cfg;
    }

    #[cfg(target_os = "macos")]
    {
        let _ = duplex_drivers;
        cfg.driver_kind = AudioDriverKind::CoreAudio;
        return cfg;
    }

    #[cfg(target_os = "linux")]
    {
        #[cfg(feature = "jack-backend")]
        {
            cfg.driver_kind = AudioDriverKind::JackPipeWire;
            cfg.asio_driver = duplex_drivers.first().cloned();
            return cfg;
        }
        #[cfg(not(feature = "jack-backend"))]
        {
            cfg.driver_kind = AudioDriverKind::CpalShared;
            cfg.asio_driver = duplex_drivers.first().cloned();
            return cfg;
        }
    }

    #[cfg(not(any(target_os = "android", target_os = "macos", target_os = "linux")))]
    {
        let out_low = default_output_name.unwrap_or("").to_ascii_lowercase();
        let best_asio = duplex_drivers
            .iter()
            .find(|d| {
                is_dedicated_hardware_asio(d)
                    && d.split_whitespace()
                        .next()
                        .map(|tok| tok.len() >= 4 && out_low.contains(&tok.to_ascii_lowercase()))
                        .unwrap_or(false)
            })
            .or_else(|| duplex_drivers.iter().find(|d| is_dedicated_hardware_asio(d)));

        if let Some(drv) = best_asio {
            cfg.driver_kind = AudioDriverKind::Asio;
            cfg.asio_driver = Some(drv.clone());
            cfg.asio_enable_input = true;
        } else {
            cfg.driver_kind = AudioDriverKind::CpalShared;
            cfg.asio_driver = duplex_drivers.first().cloned();
        }
        cfg
    }
}

// ============================================================================
// Device Enumeration & Background Audio Manager Loop
// ============================================================================

fn enumerate_duplex_driver_names() -> Vec<String> {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        backend_asio::enumerate_asio_drivers()
            .into_iter()
            .map(|e| e.name)
            .collect()
    }
    #[cfg(target_os = "linux")]
    {
        backend_alsa::enumerate_alsa_hw_cards()
    }
    #[cfg(not(any(
        all(target_os = "windows", target_arch = "x86_64"),
        target_os = "linux"
    )))]
    {
        Vec::new()
    }
}

fn enumerate_host_devices() -> (Vec<String>, Vec<String>, Option<String>, Option<String>) {
    #[cfg(target_os = "android")]
    {
        let hints = backend_android::get_android_hints();
        let ins: Vec<String> = hints
            .input_devices
            .iter()
            .map(|(_, name)| name.clone())
            .collect();
        let outs: Vec<String> = hints
            .output_devices
            .iter()
            .map(|(_, name)| name.clone())
            .collect();
        let def_in = ins.first().cloned();
        let def_out = outs.first().cloned();
        return (ins, outs, def_in, def_out);
    }

    #[cfg(not(target_os = "android"))]
    {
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
}

#[allow(clippy::too_many_arguments, unused_assignments)]
fn audio_manager_loop(
    cmd_rx: channel::Receiver<AudioCommand>,
    mut current_config: StandaloneAudioConfig,
    config_path: PathBuf,
    params: Arc<AtomicRigParams>,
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
    #[cfg(all(target_os = "linux", feature = "jack-backend"))]
    let mut active_jack: Option<backend_jack::ActiveJackStream> = None;
    #[cfg(target_os = "linux")]
    let mut active_alsa_direct: Option<backend_alsa::ActiveAlsaDirectStream> = None;
    #[cfg(target_os = "android")]
    let mut active_android: Option<backend_android::ActiveAndroidStream> = None;

    let asio_reset_requested = Arc::new(AtomicBool::new(false));

    #[cfg(not(target_os = "android"))]
    let mut active_input_stream: Option<Stream> = None;
    #[cfg(not(target_os = "android"))]
    let mut active_output_stream: Option<Stream> = None;

    macro_rules! restart_streams {
        ($cfg:expr, $notice:expr) => {{
            let cfg: &StandaloneAudioConfig = $cfg;
            let notice: Option<String> = $notice;

            // Tear down previous streams cleanly before opening replacements
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            {
                active_asio = None;
            }
            #[cfg(all(target_os = "linux", feature = "jack-backend"))]
            {
                active_jack = None;
            }
            #[cfg(target_os = "linux")]
            {
                active_alsa_direct = None;
            }
            #[cfg(target_os = "android")]
            {
                active_android = None;
            }
            #[cfg(not(target_os = "android"))]
            {
                active_input_stream = None;
                active_output_stream = None;
            }

            raw_in_peak_bits.store(0.0_f32.to_bits(), Ordering::Relaxed);
            actual_out_block_frames.store(0, Ordering::Relaxed);
            input_callbacks_seen.store(0, Ordering::Relaxed);
            input_stream_failed.store(false, Ordering::Relaxed);
            output_stream_failed.store(false, Ordering::Relaxed);
            asio_reset_requested.store(false, Ordering::Relaxed);
            input_channel_atomic.store(cfg.input_channel.as_u8(), Ordering::Relaxed);

            let (input_devices, output_devices, _def_in, default_output_name) =
                enumerate_host_devices();
            let asio_drivers = enumerate_duplex_driver_names();
            let asio_available = !asio_drivers.is_empty();
            let available_drivers = available_drivers_for_platform(asio_available);

            let mut handled = false;
            #[allow(unused_variables, unused_mut)]
            let mut fallback_reason: Option<String> = None;

            // --- PATH A (Windows x64): Native Hardware ASIO ---
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            if !handled && cfg.driver_kind == AudioDriverKind::Asio {
                let asio_entries: Vec<AsioDriverEntry> = backend_asio::enumerate_asio_drivers();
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
                            active_asio = Some(stream);

                            let mut snap = snapshot.write();
                            snap.config = cfg.clone();
                            snap.active_driver_kind = AudioDriverKind::Asio;
                            snap.available_drivers = available_drivers.clone();
                            snap.asio_drivers = asio_drivers.clone();
                            snap.asio_available = asio_available;
                            snap.input_devices = input_devices.clone();
                            snap.output_devices = output_devices.clone();
                            snap.default_output_name = default_output_name.clone();
                            snap.input_state = in_state;
                            snap.output_state = out_state;
                            snap.active_sample_rate = info.sample_rate;
                            snap.active_input_sample_rate = info.sample_rate;
                            snap.active_input_channels = info.total_in_channels;
                            snap.active_output_channels = info.total_out_channels;
                            snap.reported_rt_latency_samples = rt_lat;
                            snap.rt_priority_active = true;
                            snap.exclusive_mode_active = true;
                            snap.last_notice = notice.clone();
                            handled = true;
                        }
                        Err(err) => {
                            fallback_reason = Some(format!(
                                "ASIO unavailable ({err}) — fell back to WASAPI safely."
                            ));
                        }
                    }
                } else {
                    fallback_reason =
                        Some("No ASIO driver installed — using WASAPI safely.".to_owned());
                }
            }

            // --- PATH B (Linux & RPi 5): Synchronous Full-Duplex JACK / PipeWire-JACK ---
            #[cfg(all(target_os = "linux", feature = "jack-backend"))]
            if !handled && cfg.driver_kind == AudioDriverKind::JackPipeWire {
                let p_clone = params.clone();
                let t_clone = telemetry.clone();
                match backend_jack::ActiveJackStream::open(
                    cfg.asio_enable_input,
                    move |sr| StandaloneDspRunner::new(sr, p_clone, t_clone),
                    telemetry.clone(),
                    input_channel_atomic.clone(),
                    raw_in_peak_bits.clone(),
                    actual_out_block_frames.clone(),
                    input_callbacks_seen.clone(),
                    output_stream_failed.clone(),
                ) {
                    Ok(stream) => {
                        let sr = stream.info.sample_rate;
                        let blk = stream.info.buffer_size;
                        let in_state = if !cfg.asio_enable_input {
                            InputStreamState::Disabled
                        } else if stream.info.in_connected {
                            InputStreamState::Active("PipeWire / JACK".to_owned())
                        } else {
                            InputStreamState::NoDevicesAvailable
                        };
                        active_jack = Some(stream);
                        actual_out_block_frames.store(blk, Ordering::Relaxed);

                        let mut snap = snapshot.write();
                        snap.config = cfg.clone();
                        snap.active_driver_kind = AudioDriverKind::JackPipeWire;
                        snap.available_drivers = available_drivers.clone();
                        snap.asio_drivers = asio_drivers.clone();
                        snap.asio_available = asio_available;
                        snap.input_devices = input_devices.clone();
                        snap.output_devices = output_devices.clone();
                        snap.default_output_name = default_output_name.clone();
                        snap.input_state = in_state;
                        snap.output_state = OutputStreamState::Active("PipeWire / JACK".to_owned());
                        snap.active_sample_rate = sr;
                        snap.active_input_sample_rate = sr;
                        snap.active_input_channels = 2;
                        snap.active_output_channels = 2;
                        snap.reported_rt_latency_samples = blk * 2;
                        snap.rt_priority_active = true;
                        snap.exclusive_mode_active = false;
                        snap.last_notice = notice.clone();
                        handled = true;
                    }
                    Err(err) => {
                        fallback_reason = Some(format!(
                            "PipeWire/JACK unavailable ({err}) — fell back to ALSA safely."
                        ));
                    }
                }
            }

            // --- PATH C (Linux & RPi 5): Direct Hardware ALSA `hw:X,0` Full-Duplex ---
            #[cfg(target_os = "linux")]
            if !handled && cfg.driver_kind == AudioDriverKind::AlsaDirect {
                let target_card = cfg
                    .asio_driver
                    .clone()
                    .or_else(|| asio_drivers.first().cloned())
                    .unwrap_or_else(|| "default".to_owned());
                let p_clone = params.clone();
                let t_clone = telemetry.clone();
                match backend_alsa::ActiveAlsaDirectStream::open(
                    &target_card,
                    cfg.sample_rate,
                    cfg.buffer_size,
                    cfg.asio_enable_input,
                    move |sr| StandaloneDspRunner::new(sr, p_clone, t_clone),
                    telemetry.clone(),
                    input_channel_atomic.clone(),
                    raw_in_peak_bits.clone(),
                    actual_out_block_frames.clone(),
                    input_callbacks_seen.clone(),
                    output_stream_failed.clone(),
                ) {
                    Ok(stream) => {
                        let info = &stream.info;
                        let in_state = if !cfg.asio_enable_input {
                            InputStreamState::Disabled
                        } else if info.in_channels > 0 {
                            InputStreamState::Active(info.device_name.clone())
                        } else {
                            InputStreamState::NoDevicesAvailable
                        };
                        let mut snap = snapshot.write();
                        snap.config = cfg.clone();
                        snap.active_driver_kind = AudioDriverKind::AlsaDirect;
                        snap.available_drivers = available_drivers.clone();
                        snap.asio_drivers = asio_drivers.clone();
                        snap.asio_available = asio_available;
                        snap.input_devices = input_devices.clone();
                        snap.output_devices = output_devices.clone();
                        snap.default_output_name = default_output_name.clone();
                        snap.input_state = in_state;
                        snap.output_state = OutputStreamState::Active(info.device_name.clone());
                        snap.active_sample_rate = info.sample_rate;
                        snap.active_input_sample_rate = info.sample_rate;
                        snap.active_input_channels = info.in_channels;
                        snap.active_output_channels = info.out_channels;
                        snap.reported_rt_latency_samples = info.period_frames * 2;
                        snap.rt_priority_active = info.rt_priority;
                        snap.exclusive_mode_active = true;
                        snap.last_notice = notice.clone();
                        drop(snap);
                        active_alsa_direct = Some(stream);
                        handled = true;
                    }
                    Err(err) => {
                        fallback_reason = Some(format!(
                            "ALSA Direct unavailable ({err}) — fell back to ALSA Shared."
                        ));
                    }
                }
            }

            // --- PATH D (Android): Native Oboe / AAudio Full-Duplex ---
            #[cfg(target_os = "android")]
            if !handled {
                let hints = backend_android::get_android_hints();
                // Honor explicit user selection; if no explicit device saved yet and input is enabled,
                // auto-route to highest-priority device (Kotlin sorts USB-C OTG interfaces like MiniFuse 1 first!).
                let enable_in = cfg.asio_enable_input;
                let (in_id, resolved_in_name) = if !enable_in {
                    (None, None)
                } else if let Some(wanted) = cfg.input_device.as_deref() {
                    if let Some((id, name)) = hints.input_devices.iter().find(|(_, n)| n == wanted)
                    {
                        (Some(*id), Some(name.clone()))
                    } else if let Some((id, name)) = hints.input_devices.first() {
                        (Some(*id), Some(name.clone()))
                    } else {
                        (None, Some(wanted.to_owned()))
                    }
                } else if let Some((id, name)) = hints.input_devices.first() {
                    (Some(*id), Some(name.clone()))
                } else {
                    (None, None)
                };

                let (out_id, resolved_out_name) = if let Some(wanted) = cfg.output_device.as_deref()
                {
                    if let Some((id, name)) = hints.output_devices.iter().find(|(_, n)| n == wanted)
                    {
                        (Some(*id), Some(name.clone()))
                    } else {
                        hints
                            .output_devices
                            .first()
                            .map(|(id, n)| (Some(*id), Some(n.clone())))
                            .unwrap_or((None, None))
                    }
                } else {
                    hints
                        .output_devices
                        .first()
                        .map(|(id, n)| (Some(*id), Some(n.clone())))
                        .unwrap_or((None, None))
                };

                let p_clone = params.clone();
                let t_clone = telemetry.clone();
                let in_is_usb = resolved_in_name
                    .as_deref()
                    .map(|n| n.contains("[USB]"))
                    .unwrap_or(false);
                let out_is_usb = resolved_out_name
                    .as_deref()
                    .map(|n| n.contains("[USB]"))
                    .unwrap_or(false);
                let safe_usb_mode = cfg.driver_kind == AudioDriverKind::CpalShared;
                let prefer_exclusive_usb = cfg.driver_kind == AudioDriverKind::AndroidOboeDirect;
                let active_android_kind = match cfg.driver_kind {
                    AudioDriverKind::AndroidOboeDirect => AudioDriverKind::AndroidOboeDirect,
                    AudioDriverKind::CpalShared => AudioDriverKind::CpalShared,
                    _ => AudioDriverKind::AndroidOboe,
                };

                let mut snap = snapshot.write();
                snap.config = cfg.clone();
                snap.active_driver_kind = active_android_kind;
                snap.available_drivers = available_drivers.clone();
                snap.input_devices = input_devices.clone();
                snap.output_devices = output_devices.clone();
                snap.default_output_name = default_output_name.clone();

                match backend_android::ActiveAndroidStream::open(
                    in_id,
                    out_id,
                    in_is_usb,
                    out_is_usb,
                    prefer_exclusive_usb,
                    safe_usb_mode,
                    cfg.sample_rate,
                    cfg.buffer_size,
                    enable_in,
                    move |sr| StandaloneDspRunner::new(sr, p_clone.clone(), t_clone.clone()),
                    input_channel_atomic.clone(),
                    raw_in_peak_bits.clone(),
                    actual_out_block_frames.clone(),
                    input_callbacks_seen.clone(),
                    asio_reset_requested.clone(),
                ) {
                    Ok(stream) => {
                        let info = &stream.info;
                        telemetry
                            .sample_rate_bits
                            .store((info.sample_rate as f32).to_bits(), Ordering::Relaxed);
                        snap.input_state = if !enable_in {
                            InputStreamState::Disabled
                        } else if !hints.record_permission_granted {
                            InputStreamState::PermissionRequired
                        } else if info.input_active {
                            InputStreamState::Active(
                                resolved_in_name
                                    .unwrap_or_else(|| "Android Audio Input".to_owned()),
                            )
                        } else {
                            InputStreamState::NoDevicesAvailable
                        };
                        snap.output_state = OutputStreamState::Active(
                            resolved_out_name.unwrap_or_else(|| "Android Audio Output".to_owned()),
                        );
                        snap.active_sample_rate = info.sample_rate;
                        snap.active_input_sample_rate = info.input_sample_rate;
                        snap.active_input_channels = info.input_channels;
                        snap.active_output_channels = info.output_channels;
                        snap.reported_rt_latency_samples = info.estimated_rt_latency_samples;
                        snap.rt_priority_active = true;
                        snap.exclusive_mode_active = info.exclusive_mode;
                        snap.last_notice = notice
                            .clone()
                            .or_else(|| Some(info.diagnostic_summary.clone()));
                        drop(snap);
                        active_android = Some(stream);
                    }
                    Err(e) => {
                        snap.output_state = OutputStreamState::Error(e);
                        snap.input_state = if !hints.record_permission_granted {
                            InputStreamState::PermissionRequired
                        } else {
                            InputStreamState::NoDevicesAvailable
                        };
                        snap.last_notice = notice.clone();
                    }
                }
                handled = true;
            }

            // --- PATH E (Desktop Fallback: WASAPI / CoreAudio / ALSA via CPAL) ---
            #[cfg(not(target_os = "android"))]
            if !handled {
                let host = cpal::default_host();

                let out_device_res: Result<(Device, String), OutputStreamState> =
                    match &cfg.output_device {
                        Some(wanted) => find_output_device(&host, wanted)
                            .map(|d| (d, wanted.clone()))
                            .or_else(|| {
                                host.default_output_device().map(|d| {
                                    let actual =
                                        d.name().unwrap_or_else(|_| "Default Output".to_owned());
                                    (d, actual)
                                })
                            })
                            .ok_or(OutputStreamState::NoDevicesAvailable),
                        None => host
                            .default_output_device()
                            .map(|d| {
                                let actual =
                                    d.name().unwrap_or_else(|_| "Default Output".to_owned());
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
                let mut status_notice = fallback_reason.or(notice);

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
                                        match select_input_config(
                                            &in_device,
                                            active_sr,
                                            cfg.buffer_size,
                                        ) {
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
                                                            input_state = InputStreamState::Active(
                                                                wanted_in.clone(),
                                                            );
                                                        }
                                                        Err(e) => {
                                                            input_state = InputStreamState::Error(
                                                                format!(
                                                                    "Failed to start '{wanted_in}': {e}"
                                                                ),
                                                            );
                                                        }
                                                    },
                                                    Err(e) => {
                                                        input_state = InputStreamState::Error(
                                                            format!(
                                                                "Could not open '{wanted_in}': {e}"
                                                            ),
                                                        );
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
                                        input_state =
                                            InputStreamState::MissingSaved(wanted_in.clone());
                                        status_notice = Some(format!(
                                            "Saved input '{wanted_in}' is offline — running without input."
                                        ));
                                    }
                                }
                            }

                            let runner = StandaloneDspRunner::new(
                                active_sr as f32,
                                params.clone(),
                                telemetry.clone(),
                            );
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
                                    output_state = OutputStreamState::Error(format!(
                                        "Could not open output: {e}"
                                    ));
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

                let active_kind = if cfg!(target_os = "macos") {
                    AudioDriverKind::CoreAudio
                } else {
                    AudioDriverKind::CpalShared
                };

                let mut snap = snapshot.write();
                snap.config = cfg.clone();
                snap.active_driver_kind = active_kind;
                snap.available_drivers = available_drivers;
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
                snap.rt_priority_active = false;
                snap.exclusive_mode_active = false;
                snap.last_notice = status_notice;
            }
        }};
    }

    restart_streams!(&current_config, None);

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
                restart_streams!(&current_config, notice);
            }
            Ok(AudioCommand::RefreshDevices) => {
                restart_streams!(
                    &current_config,
                    Some("Refreshed audio devices.".to_owned())
                );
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
                if asio_reset_requested.swap(false, Ordering::Relaxed) {
                    restart_streams!(
                        &current_config,
                        Some("Audio driver settings updated — reconnected.".to_owned())
                    );
                }
            }
        }
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    drop(active_asio);
    #[cfg(all(target_os = "linux", feature = "jack-backend"))]
    drop(active_jack);
    #[cfg(target_os = "linux")]
    drop(active_alsa_direct);
    #[cfg(target_os = "android")]
    drop(active_android);
    #[cfg(not(target_os = "android"))]
    {
        drop(active_input_stream);
        drop(active_output_stream);
    }
}

// ============================================================================
// CPAL Shared / CoreAudio / WASAPI / ALSA Helpers
// ============================================================================

#[cfg(not(target_os = "android"))]
fn find_input_device(host: &cpal::Host, name: &str) -> Option<Device> {
    host.input_devices()
        .ok()?
        .find(|d| d.name().map(|n| n == name).unwrap_or(false))
}

#[cfg(not(target_os = "android"))]
fn find_output_device(host: &cpal::Host, name: &str) -> Option<Device> {
    host.output_devices()
        .ok()?
        .find(|d| d.name().map(|n| n == name).unwrap_or(false))
}

#[cfg(not(target_os = "android"))]
fn pick_buffer_size_for_range(
    pref: BufferSizePref,
    supported: &SupportedBufferSize,
) -> BufferSize {
    match supported {
        SupportedBufferSize::Unknown => BufferSize::Default,
        SupportedBufferSize::Range { min, max } => match pref {
            BufferSizePref::Auto => {
                let lowest_safe = (*min).max(64).min(*max);
                BufferSize::Fixed(lowest_safe)
            }
            BufferSizePref::Fixed(n) => BufferSize::Fixed(n.clamp(*min, *max)),
        },
    }
}

#[cfg(not(target_os = "android"))]
fn format_priority(fmt: SampleFormat) -> i32 {
    match fmt {
        SampleFormat::F32 => 40,
        SampleFormat::I32 => 30,
        SampleFormat::I16 => 20,
        SampleFormat::F64 => 15,
        _ => 5,
    }
}

#[cfg(not(target_os = "android"))]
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

#[cfg(not(target_os = "android"))]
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

#[cfg(not(target_os = "android"))]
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

#[cfg(not(target_os = "android"))]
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
                device,
                c,
                channels,
                in_sr,
                out_sr,
                peak_decay,
                prod,
                in_ch_mode.clone(),
                raw_in_peak_bits.clone(),
                in_callbacks_seen.clone(),
                in_failed.clone(),
            ),
            SampleFormat::I16 => build_typed_input_stream_recoverable::<i16>(
                device,
                c,
                channels,
                in_sr,
                out_sr,
                peak_decay,
                prod,
                in_ch_mode.clone(),
                raw_in_peak_bits.clone(),
                in_callbacks_seen.clone(),
                in_failed.clone(),
            ),
            SampleFormat::I32 => build_typed_input_stream_recoverable::<i32>(
                device,
                c,
                channels,
                in_sr,
                out_sr,
                peak_decay,
                prod,
                in_ch_mode.clone(),
                raw_in_peak_bits.clone(),
                in_callbacks_seen.clone(),
                in_failed.clone(),
            ),
            SampleFormat::U16 => build_typed_input_stream_recoverable::<u16>(
                device,
                c,
                channels,
                in_sr,
                out_sr,
                peak_decay,
                prod,
                in_ch_mode.clone(),
                raw_in_peak_bits.clone(),
                in_callbacks_seen.clone(),
                in_failed.clone(),
            ),
            SampleFormat::F64 => build_typed_input_stream_recoverable::<f64>(
                device,
                c,
                channels,
                in_sr,
                out_sr,
                peak_decay,
                prod,
                in_ch_mode.clone(),
                raw_in_peak_bits.clone(),
                in_callbacks_seen.clone(),
                in_failed.clone(),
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

#[cfg(not(target_os = "android"))]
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

#[cfg(not(target_os = "android"))]
struct CpalOutputState {
    runner: StandaloneDspRunner,
    input_consumer: Option<rtrb::Consumer<f32>>,
    target_cushion: usize,
    actual_out_block_frames: Arc<AtomicU32>,
    rt_promoted: bool,
}

#[cfg(not(target_os = "android"))]
impl CpalOutputState {
    fn process_output<T>(&mut self, data: &mut [T], out_channels: usize)
    where
        T: cpal::SizedSample + FromSample<f32>,
    {
        if !self.rt_promoted {
            let _ = rt_prio::promote_current_thread_for_audio();
            self.rt_promoted = true;
        }
        if out_channels == 0 || data.is_empty() {
            return;
        }
        let total_frames = data.len() / out_channels;
        if total_frames == 0 {
            return;
        }
        self.actual_out_block_frames
            .store(total_frames as u32, Ordering::Relaxed);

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

#[cfg(not(target_os = "android"))]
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
    let engine = CpalOutputState {
        runner,
        input_consumer,
        target_cushion,
        actual_out_block_frames,
        rt_promoted: false,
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
                device,
                c,
                out_channels,
                eng,
                out_failed.clone(),
            ),
            SampleFormat::I16 => build_typed_output_stream_recoverable::<i16>(
                device,
                c,
                out_channels,
                eng,
                out_failed.clone(),
            ),
            SampleFormat::I32 => build_typed_output_stream_recoverable::<i32>(
                device,
                c,
                out_channels,
                eng,
                out_failed.clone(),
            ),
            SampleFormat::U16 => build_typed_output_stream_recoverable::<u16>(
                device,
                c,
                out_channels,
                eng,
                out_failed.clone(),
            ),
            SampleFormat::F64 => build_typed_output_stream_recoverable::<f64>(
                device,
                c,
                out_channels,
                eng,
                out_failed.clone(),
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

#[cfg(not(target_os = "android"))]
fn build_typed_output_stream_recoverable<T>(
    device: &Device,
    cfg: &StreamConfig,
    out_channels: usize,
    engine: CpalOutputState,
    out_failed: Arc<AtomicBool>,
) -> Result<Stream, (String, CpalOutputState)>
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
    fn test_config_persistence_and_v30_wasapi_alias_compatibility() {
        let dir = std::env::temp_dir().join("cleanroom_rig_audio_v31_cfg_test");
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

        // Legacy v3.0 JSON using `"Wasapi"` must deserialize cleanly into `CpalShared`
        let legacy_json = r#"{
            "driver_kind": "Wasapi",
            "input_device": "Input 1 (2- Minifuse 1)",
            "output_device": null,
            "sample_rate": 48000
        }"#;
        let parsed: StandaloneAudioConfig =
            serde_json::from_str(legacy_json).expect("legacy v3.0 config compatibility");
        assert_eq!(parsed.driver_kind, AudioDriverKind::CpalShared);

        std::fs::write(&path, "{ corrupt json !!!").expect("write corrupt");
        assert!(load_config_from_path(&path).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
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

        let empty = smart_initial_config(&[], &[], None, Some("Speakers"));
        assert_eq!(empty.driver_kind, AudioDriverKind::CpalShared);
        assert_eq!(empty.input_device, None);
    }

    #[cfg(not(target_os = "android"))]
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

    #[cfg(not(target_os = "android"))]
    #[test]
    fn test_output_engine_handles_odd_1056_buffer_and_measures_cpu() {
        let params = Arc::new(AtomicRigParams::default());
        let telemetry = Arc::new(UiTelemetry::default());
        let runner = StandaloneDspRunner::new(48_000.0, params, telemetry.clone());
        let actual_blk = Arc::new(AtomicU32::new(0));

        let mut engine = CpalOutputState {
            runner,
            input_consumer: None,
            target_cushion: 64,
            actual_out_block_frames: actual_blk.clone(),
            rt_promoted: true,
        };

        let mut stereo_buf = vec![0.0_f32; 1056 * 2];
        engine.process_output(&mut stereo_buf, 2);
        assert_eq!(actual_blk.load(Ordering::Relaxed), 1056);
        assert!(stereo_buf.iter().all(|s| s.is_finite()));
        assert!(telemetry.cpu_load_pct().is_finite());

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
    fn test_live_standalone_controller_missing_input_never_crash() {
        let dir = std::env::temp_dir().join("cleanroom_rig_live_ctrl_v31_test");
        let _ = std::fs::remove_dir_all(&dir);
        let cfg_path = dir.join("standalone_audio.json");

        let missing_cfg = StandaloneAudioConfig {
            driver_kind: AudioDriverKind::CpalShared,
            asio_driver: None,
            asio_enable_input: true,
            input_device: Some("Unplugged Phantom Interface 9000".to_owned()),
            input_channel: InputChannelMode::Ch1,
            output_device: None,
            sample_rate: 48_000,
            buffer_size: BufferSizePref::Auto,
        };
        save_config_to_path(&cfg_path, &missing_cfg).expect("seed missing config");

        let params = Arc::new(AtomicRigParams::default());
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

        ctrl.set_input_device(None);
        let d3 = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < d3 {
            snap = ctrl.snapshot();
            if matches!(
                snap.input_state,
                InputStreamState::Disabled | InputStreamState::NoDevicesAvailable
            ) {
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
