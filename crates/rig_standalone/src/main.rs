//! Desktop & Raspberry Pi 5 Standalone Entry Point (`Windows`, `macOS`, `Linux`, `RPi 5`).
//!
//! CLI flags (especially useful for Raspberry Pi 5 kiosk / headless pedalboards):
//! - `--fullscreen` / `--kiosk`: launch borderless fullscreen for 5"/7" HDMI/DSI touchscreens
//! - `--headless`: run audio DSP + MIDI footswitch + Web Remote with zero GPU/display needed
//! - `--web-port <PORT>`: start embedded touch Web Remote UI (when built with `--features web-remote`)
//! - `--driver asio|jack|alsa|cpal`: override saved audio driver on launch
//! - `--preset <NAME>`: load matching factory or user preset on startup
//! - `--config-dir <PATH>`: override persistent config & presets directory

#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

use cleanroom_guitar_rig_lib::app::CleanRoomStandaloneApp;
use rig_audio::StandaloneAudioController;
use rig_state::{
    factory_presets, list_user_presets, presets_dir, set_platform_data_dir, AtomicRigParams,
    AudioDriverKind, UiTelemetry,
};
use rig_ui::skin;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Default)]
struct CliOpts {
    headless: bool,
    fullscreen: bool,
    web_port: Option<u16>,
    driver_override: Option<AudioDriverKind>,
    preset_name: Option<String>,
    config_dir: Option<PathBuf>,
}

fn parse_cli() -> Result<CliOpts, String> {
    let mut opts = CliOpts::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--headless" => opts.headless = true,
            "--fullscreen" | "--kiosk" => opts.fullscreen = true,
            "--web-port" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--web-port requires a port number".to_owned())?;
                opts.web_port = Some(
                    val.parse::<u16>()
                        .map_err(|_| format!("invalid --web-port '{val}'"))?,
                );
            }
            "--driver" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--driver requires asio|jack|alsa|cpal|coreaudio".to_owned())?;
                opts.driver_override = Some(match val.to_ascii_lowercase().as_str() {
                    "asio" => AudioDriverKind::Asio,
                    "jack" | "pipewire" | "pw" => AudioDriverKind::JackPipeWire,
                    "alsa" | "alsa-direct" | "hw" => AudioDriverKind::AlsaDirect,
                    "coreaudio" => AudioDriverKind::CoreAudio,
                    "cpal" | "wasapi" | "shared" => AudioDriverKind::CpalShared,
                    other => return Err(format!("unknown --driver '{other}'")),
                });
            }
            "--preset" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--preset requires a preset name".to_owned())?;
                opts.preset_name = Some(val);
            }
            "--config-dir" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--config-dir requires a path".to_owned())?;
                opts.config_dir = Some(PathBuf::from(val));
            }
            "-h" | "--help" => {
                println!(
                    "CleanRoom Guitar Rig Standalone\n\
                     Usage: cleanroom-guitar-rig [OPTIONS]\n\
                     Options:\n\
                       --fullscreen, --kiosk    Fullscreen mode (ideal for RPi 5 touchscreen)\n\
                       --headless               No-GUI pedalboard mode (DSP + MIDI + Web Remote)\n\
                       --web-port <PORT>        Start embedded Web Remote UI (requires web-remote feature)\n\
                       --driver <KIND>          asio | jack | alsa | coreaudio | cpal\n\
                       --preset <NAME>          Load matching factory/user preset at startup\n\
                       --config-dir <PATH>      Override persistent config directory"
                );
                std::process::exit(0);
            }
            _ => {}
        }
    }
    Ok(opts)
}

fn apply_startup_preset(params: &AtomicRigParams, query: &str) {
    let q = query.to_ascii_lowercase();
    for p in factory_presets() {
        if p.name.to_ascii_lowercase().contains(&q) {
            p.apply_to_bridge(params);
            return;
        }
    }
    for (_, p) in list_user_presets(&presets_dir()) {
        if p.name.to_ascii_lowercase().contains(&q) {
            p.apply_to_bridge(params);
            return;
        }
    }
}

fn main() {
    let opts = match parse_cli() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("CleanRoom Guitar Rig CLI error: {e}");
            std::process::exit(2);
        }
    };

    if let Some(dir) = opts.config_dir {
        set_platform_data_dir(dir);
    }

    let params = Arc::new(AtomicRigParams::default());
    if let Some(ref preset_q) = opts.preset_name {
        apply_startup_preset(&params, preset_q);
    }
    let telemetry = Arc::new(UiTelemetry::default());
    let audio = StandaloneAudioController::start(params.clone(), telemetry.clone());

    if let Some(drv) = opts.driver_override {
        audio.set_driver_kind(drv);
    }

    #[cfg(feature = "web-remote")]
    let _web_guard = opts
        .web_port
        .or(if opts.headless { Some(8080) } else { None })
        .map(|port| {
            cleanroom_guitar_rig_lib::web_remote::spawn_web_remote(
                port,
                params.clone(),
                telemetry.clone(),
                audio.clone(),
            )
        });

    if opts.headless {
        #[cfg(feature = "midi")]
        let _midi = rig_audio::midi::MidiFootswitchController::connect_all(params.clone());

        println!("CleanRoom Guitar Rig running in --headless pedalboard mode. Press Ctrl+C to quit.");
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
    }

    let mut viewport = egui::ViewportBuilder::default()
        .with_inner_size([skin::WINDOW_WIDTH, skin::WINDOW_HEIGHT])
        .with_min_inner_size([640.0, 360.0])
        .with_title("CleanRoom Guitar Rig");
    if opts.fullscreen {
        viewport = viewport.with_fullscreen(true);
    }

    let native_options = eframe::NativeOptions {
        viewport,
        vsync: true,
        ..Default::default()
    };

    let p_app = params.clone();
    let t_app = telemetry.clone();
    let a_app = audio.clone();
    if let Err(e) = eframe::run_native(
        "CleanRoom Guitar Rig",
        native_options,
        Box::new(move |cc| Ok(Box::new(CleanRoomStandaloneApp::new(cc, p_app, t_app, a_app)))),
    ) {
        eprintln!("Failed to launch CleanRoom Guitar Rig UI: {e}");
        audio.shutdown();
        std::process::exit(1);
    }
}
