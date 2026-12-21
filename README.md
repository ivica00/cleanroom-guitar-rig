# CleanRoom Guitar Rig v3.0

Ultra-low-latency, zero-allocation real-time guitar amplifier & studio effects suite written in **Rust** (`dsp_core` + `nih-plug` / `egui`), shipping as a **Windows Standalone App (with native 64-bit ASIO + WASAPI)**, **VST3**, and **CLAP** plugin.

![CleanRoom Guitar Rig v3.0](docs/screenshot.png)

## Download (Windows x64)

Grab the latest pre-built **`CleanRoom-Guitar-Rig-v3.0.0-win64.zip`** from the [Releases](https://github.com/ivica00/cleanroom-guitar-rig/releases) page:

- **Standalone App:** Extract and run `CleanRoom Guitar Rig.exe` (auto-detects native hardware ASIO drivers with persistent Audio I/O settings in `%APPDATA%\CleanRoomGuitarRig\standalone_audio.json`, plus safe WASAPI & offline No-Input fallback).
- **VST3 Plugin:** Copy the `CleanRoom Guitar Rig.vst3` folder to `C:\Program Files\Common Files\VST3\`.

## Key Features

- **4 Boutique Amp Models (`Slimmable Parametric NAM A2+` + Differential Passive TMB Tone Stack):**
  - **Clean**, **Crunch**, **Rhythm**, and **Lead** — each with its own photorealistic hardware skin, dynamic glowing/dimmed tubes on power toggle, and 61-frame 3D rotary knobs.
  - **Runtime Quality Toggle:** Switch seamlessly between **A2-Full** (`~2.4%` of 1 CPU core @ 48 kHz) and **A2-Lite** (`~0.8%` CPU for low-power devices).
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
- **Native 64-bit Windows ASIO & Low-Latency WASAPI Standalone Host:**
  - Synchronized full-duplex ASIO callback (`0` ring-buffer lag), selectable buffer sizes (`Auto (Min) / 16 / 32 / 64 / 128 / 256 / 512`), live `Ch 1 / Ch 2 / Sum L+R` routing, 1-click native ASIO Control Panel, live hardware round-trip latency readout, and crash-proof offline/unplugged handling.

## Architecture

| Crate | Purpose |
|---|---|
| `crates/dsp_core` | Pure, zero-allocation (`assert_no_alloc`-verified) `f32` SIMD DSP engine (`pulp` AVX2/NEON + `realfft`). |
| `crates/rig_plugin` | `nih-plug` VST3 / CLAP wrapper, photorealistic `egui` UI skin engine, and Standalone ASIO/WASAPI host (`rig_standalone`). |

## Building from Source

Requires Rust 1.80+ (`rustup`).

```bash
# Run full unit & zero-allocation test suite
cargo test --workspace

# Build optimized release Standalone + VST3/CLAP library
cargo build --release -p rig_plugin --lib --bin rig_standalone
```

Outputs on Windows x64:
- Standalone executable: `target/release/rig_standalone.exe`
- Plugin library: `target/release/rig_plugin.dll` (rename to `.clap` for CLAP, or place inside `CleanRoom Guitar Rig.vst3/Contents/x86_64-win/CleanRoom Guitar Rig.vst3` for VST3)

## License

MIT — see [LICENSE](LICENSE).
