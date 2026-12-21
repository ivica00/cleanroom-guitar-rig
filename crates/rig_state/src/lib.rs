//! `rig_state`: Platform- and host-agnostic parameter state, lock-free telemetry,
//! `ParamBridge` UI abstraction, JSON presets, and cross-platform config paths.
//!
//! Zero OS windowing, zero `nih_plug`, zero audio-driver dependencies — compiles cleanly
//! on Windows, macOS, Linux, Raspberry Pi 5 (aarch64), and Android (arm64-v8a).

pub mod audio_types;
pub mod bridge;
pub mod params;
pub mod paths;
pub mod preset;
pub mod safe_area;
pub mod telemetry;

pub use audio_types::{
    AudioControllerBridge, AudioDriverKind, AudioSnapshot, BufferSizePref, InputChannelMode,
    InputStreamState, OutputStreamState, StandaloneAudioConfig,
};
pub use bridge::ParamBridge;
pub use params::{
    AmpChoice, AtomicRigParams, BoolParamId, CabChoice, FloatParamId, FloatParamSpec, ParamUnit,
    PreFxChoice, QualityChoice,
};
pub use paths::{
    app_config_dir, default_audio_config_path, presets_dir, set_platform_data_dir,
};
pub use preset::{
    factory_presets, list_user_presets, load_preset_from_path, save_preset_to_path, RigPreset,
};
pub use safe_area::{safe_area_insets, set_safe_area_insets, SafeAreaInsets};
pub use telemetry::UiTelemetry;
