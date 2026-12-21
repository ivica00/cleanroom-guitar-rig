# CleanRoom Guitar Rig v3.1

Ultra-low-latency, zero-allocation real-time guitar amplifier & studio effects suite written in **Rust** (`dsp_core` + `egui` / `nih-plug`), shipping as a **Cross-Platform Standalone App** (**Windows ASIO/WASAPI**, **macOS CoreAudio**, **Linux PipeWire/JACK/ALSA**, **Raspberry Pi 5 Kiosk/Headless Pedalboard**, and **Android Oboe/AAudio**) plus **VST3** and **CLAP** plugins.

![CleanRoom Guitar Rig](docs/screenshot.png)

## Download

Grab pre-built releases from the [Releases](https://github.com/ivica00/cleanroom-guitar-rig/releases) page, or build from source for your target platform below.

- **Windows Standalone App:** Extract and run `CleanRoom Guitar Rig.exe` (auto-detects native hardware ASIO drivers with persistent Audio I/O settings in `%APPDATA%\CleanRoomGuitarRig\standalone_audio.json`, plus safe WASAPI & offline No-Input fallback).
- **VST3 / CLAP Plugin:** Copy `CleanRoom Guitar Rig.vst3` to `C:\Program Files\Common Files\VST3\` (or your platform's VST3/CLAP folder).

## Key Features

- **4 Boutique Amp Models (`Slimmable Parametric NAM A2+` + Differential Passive TMB Tone Stack):**
  - **Clean**, **Crunch**, **Rhythm**, and **Lead** — each with its own photorealistic hardware skin, dynamic glowing/dimmed tubes on power toggle, and compact GPU-friendly 2D rotary knob sprite atlases.
  - **Runtime Quality Toggle:** Switch seamlessly between **A2-Full** (`~2.4%` of 1 CPU core @ 48 kHz) and **A2-Lite** (`~0.8%` CPU for mobile / embedded devices).
  - **Interactive 3rd-Order Passive TMB Tone Stack** (Yeh–Abel–Smith topology) + post-power-amp **Presence** & **Resonance** NFB controls.
- **Polyphonic Pitch Transpose (`-12 .. +12 st`):**
  - **0.00 ms bit-exact bypass** at `0 st`; `~5.3 ms` attack latency when shifted.
  - Full `96..2400`-sample common-period BACF + causal NCC sub-sample phase lock + 8-point Kaiser windowed-sinc interpolation keeps both single notes and simultaneous dyads / power chords clean and warble-free.
- **Zero-Latency Living Cab (`8192`-sample 4-tier NUPC):**
  - `0`-sample partitioned FFT convolution (`Modern 4×12` & `Open 2×12`, plus Cab Bypass for external IR loaders).
  - Optional **Klippel Speaker Dynamics**, **Reactive Impedance**, **HD Clarity**, and **True-Stereo Diffused Studio Room** tucked cleanly in the collapsible **Studio Extras** drawer (pure dry `0%` defaults).
- **Zero-Friction Input Chain:**
  - **1-Click Pickup Calibration** (measures your guitar's pickup output & noise floor automatically).
  - **Dual-Point DI-Sidechain Noise Gate (`0 ms`):** Pre-amp + post-amp synchronized gating keyed directly from the clean DI with program-dependent release.
  - **Surgical Auto-Hum (`50/60 Hz`, opt-in, `0 ms`):** Narrow bounded-depth peaking cuts that stay in bit-exact bypass on clean interfaces.
  - **2 ADAA Pre-FX Stompboxes:** Mid-hump Overdrive (`TS`) and Clean Tight Boost.
- **Cross-Platform Low-Latency Audio, Presets, MIDI & Mobile/Pedalboard Modes:**
  - **Windows:** Synchronized full-duplex native 64-bit ASIO (`0` ring-buffer lag), selectable buffer sizes (`Auto / 16..512`), live `Ch 1 / Ch 2 / Sum L+R` routing, 1-click ASIO Control Panel, plus WASAPI & offline fallback.
  - **Android (`platforms/android/`):** `eframe` GLES 3.0 + `GameActivity` + Oboe/AAudio low-latency USB-C OTG & built-in audio, `AudioForegroundService`, display cutout safe-area handling, and 16 KB ELF page-size alignment (Android 15/16 ready).
  - **macOS (`platforms/macos/`):** Universal (`arm64` + `x86_64`) CoreAudio `.app` + VST3/CLAP bundling script.
  - **Linux & Raspberry Pi 5 (`platforms/linux/`):** PipeWire/JACK synchronous full-duplex + Direct ALSA (`hw:`), USB MIDI footswitch (`--features midi`), touchscreen `--kiosk` mode, `--headless` pedalboard mode, and embedded `--web-port <PORT>` touch Web Remote UI (`--features web-remote`).
  - **Factory & User Presets:** JSON preset persistence across all platforms.

## Architecture

| Crate | Purpose |
|---|---|
| `crates/dsp_core` | Pure, zero-allocation (`assert_no_alloc`-verified) `f32` SIMD DSP engine (`pulp` AVX2/NEON + `realfft`). |
| `crates/rig_state` | Lock-free `AtomicRigParams`, `ParamBridge`, telemetry, factory/user JSON presets, safe-area insets, and cross-platform config paths. |
| `crates/rig_ui` | Photorealistic `egui` faceplate skin engine, GPU-friendly knob sprite atlases, touch/desktop ergonomics, and cross-platform Audio I/O panel. |
| `crates/rig_audio` | Multi-backend real-time audio host (Windows ASIO/WASAPI, macOS CoreAudio, Linux PipeWire/JACK & ALSA Direct, Android Oboe/AAudio), lock-free ring bridge, RT thread priority, and USB MIDI. |
| `crates/rig_plugin` | `nih-plug` VST3 / CLAP wrapper bridging DAW host parameters to `rig_state` and `rig_ui`. |
| `crates/rig_standalone` | Standalone desktop/RPi 5 CLI (`--kiosk`, `--headless`, `--web-port`, `--driver`, `--preset`) and Android `GameActivity` JNI entry point. |

## Building from Source

Requires Rust 1.80+ (`rustup`).

```bash
# Run full unit & zero-allocation test suite across all 6 crates
cargo test --workspace

# Build optimized release Standalone + VST3/CLAP library
cargo build --release -p rig_standalone -p rig_plugin
```

Platform packaging scripts:
- **Windows:** `target/release/cleanroom-guitar-rig.exe` & `target/release/rig_plugin.dll` (VST3/CLAP)
- **macOS Universal:** `./platforms/macos/bundle_macos.sh`
- **Linux / Raspberry Pi 5:** `./platforms/linux/build_linux.sh` and `sudo ./platforms/linux/rpi5-setup.sh`
- **Android APK (`arm64-v8a` + `x86_64`):** `platforms/android/build_android.ps1` (Windows) or `./platforms/android/build_android.sh` (Linux/macOS)

## License

MIT OR Apache-2.0 — see [LICENSE](LICENSE).
