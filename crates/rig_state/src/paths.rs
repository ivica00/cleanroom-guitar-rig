//! Cross-platform config and preset directories for Windows, macOS, Linux, Raspberry Pi 5,
//! and Android.

use std::path::PathBuf;
use std::sync::OnceLock;

static PLATFORM_DATA_DIR: OnceLock<PathBuf> = OnceLock::new();

/// Register an explicit writable app data directory (e.g. from `AndroidApp::internal_data_path()`
/// in `android_main`, or via CLI `--config-dir`). Safe to call once at startup.
pub fn set_platform_data_dir(dir: PathBuf) {
    let _ = PLATFORM_DATA_DIR.set(dir);
}

/// Platform-appropriate persistent configuration root for CleanRoom Guitar Rig:
/// - **Android** (or explicit override): registered `PLATFORM_DATA_DIR`
/// - **Windows:** `%APPDATA%\CleanRoomGuitarRig` (fallback `%USERPROFILE%\.cleanroom_guitar_rig`)
/// - **macOS:** `~/Library/Application Support/CleanRoomGuitarRig`
/// - **Linux / Raspberry Pi 5:** `$XDG_CONFIG_HOME/CleanRoomGuitarRig` (fallback `~/.config/CleanRoomGuitarRig`)
pub fn app_config_dir() -> PathBuf {
    if let Some(dir) = PLATFORM_DATA_DIR.get() {
        return dir.clone();
    }

    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.trim().is_empty() {
                return PathBuf::from(appdata).join("CleanRoomGuitarRig");
            }
        }
        if let Ok(profile) = std::env::var("USERPROFILE") {
            if !profile.trim().is_empty() {
                return PathBuf::from(profile).join(".cleanroom_guitar_rig");
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join("Library")
                    .join("Application Support")
                    .join("CleanRoomGuitarRig");
            }
        }
    }

    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("CleanRoomGuitarRig");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join(".config")
                    .join("CleanRoomGuitarRig");
            }
        }
    }

    PathBuf::from(".")
}

/// Persistent audio device & buffer configuration file path.
pub fn default_audio_config_path() -> PathBuf {
    app_config_dir().join("standalone_audio.json")
}

/// Directory storing user-saved JSON tone presets.
pub fn presets_dir() -> PathBuf {
    app_config_dir().join("presets")
}
