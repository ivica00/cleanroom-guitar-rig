//! `rig_standalone`: 100% Rust Cross-Platform Standalone Host (`eframe 0.31` + `rig_audio`).
//!
//! Zero `nih_plug` / `baseview` dependency — builds cleanly as:
//! - Native desktop executable on Windows (x64), macOS (Apple Silicon + Intel), Linux (x86_64),
//!   and Raspberry Pi 5 (`aarch64`) with Wayland/X11/GLES 3.1 + optional `--headless` pedalboard mode.
//! - Native Android `cdylib` (`libcleanroom_guitar_rig_lib.so`) with `android_main` + JNI AudioManager bridge.

pub mod app;
#[cfg(target_os = "android")]
pub mod android;
#[cfg(feature = "web-remote")]
pub mod web_remote;
