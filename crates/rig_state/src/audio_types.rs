//! Platform-agnostic standalone audio configuration, snapshot state, and UI bridge trait.
//!
//! Kept inside `rig_state` with zero audio-driver dependencies so `rig_ui` can render the
//! full multi-platform Audio Settings panel without pulling in `cpal`, `jack`, `alsa`, or `oboe`.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Audio backend architecture selectable in Standalone Audio Settings across all 5 platforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AudioDriverKind {
    /// Native hardware ASIO driver (Windows x64 — lowest latency, full-duplex, 0 ring lag).
    Asio,
    /// Native macOS CoreAudio HAL (low-latency Apple Silicon & Intel).
    CoreAudio,
    /// Synchronous full-duplex JACK / PipeWire-JACK (Linux Desktop & Raspberry Pi 5).
    JackPipeWire,
    /// Direct hardware ALSA `hw:X,0` full-duplex (Raspberry Pi 5 headless / kiosk pedalboard).
    AlsaDirect,
    /// Native Android Oboe / AAudio (`LowLatency` + `Shared` FAST track, USB-C safe default).
    AndroidOboe,
    /// Native Android Oboe / AAudio Pure Direct (`LowLatency` + `Exclusive` MMAP hardware bypass).
    AndroidOboeDirect,
    /// OS shared audio via CPAL (WASAPI on Windows, CoreAudio on macOS, ALSA on Linux).
    /// Accepts legacy `"Wasapi"` JSON values for 100% backward compatibility with v3.0 configs!
    #[default]
    #[serde(alias = "Wasapi")]
    CpalShared,
}

impl AudioDriverKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Asio => "ASIO",
            Self::CoreAudio => "CoreAudio",
            Self::JackPipeWire => "JACK/PW",
            Self::AlsaDirect => "ALSA HW",
            Self::AndroidOboe => "AAudio",
            Self::AndroidOboeDirect => "Direct",
            Self::CpalShared => {
                #[cfg(target_os = "windows")]
                {
                    "WASAPI"
                }
                #[cfg(target_os = "macos")]
                {
                    "CoreAudio"
                }
                #[cfg(target_os = "android")]
                {
                    "SafeUSB"
                }
                #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "android")))]
                {
                    "ALSA"
                }
            }
        }
    }

    pub fn pill_label(self) -> &'static str {
        match self {
            Self::Asio => "ASIO (Lowest Latency)",
            Self::CoreAudio => "CoreAudio (Low Latency)",
            Self::JackPipeWire => "PipeWire / JACK (Full-Duplex)",
            Self::AlsaDirect => "ALSA Direct (hw:)",
            Self::AndroidOboe => "AAudio (USB Fast)",
            Self::AndroidOboeDirect => "AAudio (Pure Direct)",
            Self::CpalShared => {
                #[cfg(target_os = "windows")]
                {
                    "WASAPI (Shared)"
                }
                #[cfg(target_os = "macos")]
                {
                    "CoreAudio (Shared)"
                }
                #[cfg(target_os = "android")]
                {
                    "AAudio (Safe USB)"
                }
                #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "android")))]
                {
                    "ALSA (Shared)"
                }
            }
        }
    }

    /// True if this driver operates in synchronous full-duplex mode on a single hardware interface.
    pub const fn is_single_device_duplex(self) -> bool {
        matches!(self, Self::Asio | Self::JackPipeWire | Self::AlsaDirect)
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
    #[inline]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Ch1 => 0,
            Self::Ch2 => 1,
            Self::SumLR => 2,
        }
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Ch2,
            2 => Self::SumLR,
            _ => Self::Ch1,
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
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
    /// Prefer the lowest safe hardware buffer size (e.g. `32`–`64` smp on ASIO/JACK/AAudio).
    #[default]
    Auto,
    /// Explicit requested buffer size in frames (`16`, `32`, `64`, `128`, `256`, `512`).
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

/// Persisted standalone audio device preferences (backward compatible with v3.0 JSON).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StandaloneAudioConfig {
    /// Active driver family (`ASIO`, `CoreAudio`, `JackPipeWire`, `AlsaDirect`, `AndroidOboe`, `CpalShared`).
    #[serde(default)]
    pub driver_kind: AudioDriverKind,
    /// Selected native ASIO driver name (Windows) or Direct ALSA card ID (Linux/RPi5).
    #[serde(default)]
    pub asio_driver: Option<String>,
    /// Whether hardware input is active in single-device duplex mode (`false` = Safe Offline).
    #[serde(default = "default_true")]
    pub asio_enable_input: bool,
    /// Selected input device name, or `None` for explicit "No Input (Disabled)".
    pub input_device: Option<String>,
    #[serde(default)]
    pub input_channel: InputChannelMode,
    /// Selected output device name, or `None` for "System Default Output".
    pub output_device: Option<String>,
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    #[serde(default)]
    pub buffer_size: BufferSizePref,
}

impl Default for StandaloneAudioConfig {
    fn default() -> Self {
        Self {
            driver_kind: AudioDriverKind::CpalShared,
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
    PermissionRequired,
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
    /// Driver kinds available on the current OS/hardware (e.g. `[Asio, CpalShared]` on Win).
    pub available_drivers: Vec<AudioDriverKind>,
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
    /// Reported total hardware round-trip latency in samples (`0` if backend doesn't report it).
    pub reported_rt_latency_samples: u32,
    /// True if real-time thread priority (SCHED_FIFO / RTKit / MMCSS / AAudio RT) is active.
    pub rt_priority_active: bool,
    /// True if exclusive / MMAP low-latency mode is active (Android AAudio / ASIO / ALSA HW).
    pub exclusive_mode_active: bool,
    pub config_path: PathBuf,
    pub last_notice: Option<String>,
}

/// Thread-safe control interface exposed by `rig_audio::StandaloneAudioController` to `rig_ui`.
pub trait AudioControllerBridge: Send + Sync {
    fn snapshot(&self) -> AudioSnapshot;
    fn raw_input_peak(&self) -> f32;
    fn actual_output_block_frames(&self) -> u32;
    fn set_driver_kind(&self, kind: AudioDriverKind);
    fn set_asio_driver(&self, driver_name: Option<String>);
    fn set_asio_enable_input(&self, enable: bool);
    fn open_asio_control_panel(&self);
    fn set_input_device(&self, device_name: Option<String>);
    fn set_input_channel(&self, mode: InputChannelMode);
    fn set_output_device(&self, device_name: Option<String>);
    fn set_sample_rate(&self, sample_rate: u32);
    fn set_buffer_size(&self, pref: BufferSizePref);
    fn refresh_devices(&self);
}
