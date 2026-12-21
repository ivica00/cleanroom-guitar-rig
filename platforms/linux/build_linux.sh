#!/usr/bin/env bash
# Build CleanRoom Guitar Rig for Linux Desktop (x86_64) or Raspberry Pi 5 (aarch64).
# Includes PipeWire/JACK full-duplex, Direct ALSA hw:, USB MIDI footswitch, and Web Remote!
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUST_RIG_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
ARCH="$(uname -m)"
DIST_DIR="$RUST_RIG_DIR/dist/linux-$ARCH"
mkdir -p "$DIST_DIR"

EXTRA_RUSTFLAGS=""
if [[ "$ARCH" == "aarch64" ]]; then
  # Tune NEON/FMA codegen specifically for Raspberry Pi 5 Cortex-A76 (and modern ARMv8.2)
  EXTRA_RUSTFLAGS="-C target-cpu=cortex-a76"
fi

FEATURES="glow,midi,web-remote"
if pkg-config --exists jack 2>/dev/null; then
  FEATURES="$FEATURES,jack-backend"
  echo "Detected libjack / pipewire-jack -> enabling synchronous full-duplex JACK/PipeWire backend."
else
  echo "Note: libjack-dev not found -> building with ALSA Direct (hw:) + CPAL Shared backends."
fi

echo "[1/2] Building rig_standalone ($ARCH, features=$FEATURES)..."
RUSTFLAGS="$EXTRA_RUSTFLAGS" cargo build \
  --manifest-path "$RUST_RIG_DIR/Cargo.toml" \
  -p rig_standalone \
  --release \
  --features "$FEATURES"

echo "[2/2] Building rig_plugin (VST3/CLAP)..."
RUSTFLAGS="$EXTRA_RUSTFLAGS" cargo build \
  --manifest-path "$RUST_RIG_DIR/Cargo.toml" \
  -p rig_plugin \
  --release

cp "$RUST_RIG_DIR/target/release/cleanroom-guitar-rig" "$DIST_DIR/"
cp "$SCRIPT_DIR/cleanroom-guitar-rig.desktop" "$DIST_DIR/"

# Assemble standard Linux VST3 & CLAP bundles
VST3_ARCH_DIR="$DIST_DIR/CleanRoom Guitar Rig.vst3/Contents/${ARCH}-linux"
mkdir -p "$VST3_ARCH_DIR"
cp "$RUST_RIG_DIR/target/release/librig_plugin.so" "$VST3_ARCH_DIR/CleanRoom Guitar Rig.so"
cp "$RUST_RIG_DIR/target/release/librig_plugin.so" "$DIST_DIR/CleanRoom Guitar Rig.clap"

echo "Done! Linux artifacts ready in: $DIST_DIR"
