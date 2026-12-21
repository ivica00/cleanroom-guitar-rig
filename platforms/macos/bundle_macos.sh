#!/usr/bin/env bash
# Build Universal macOS .app (Apple Silicon arm64 + Intel x86_64) + Universal VST3 / CLAP.
# Run on macOS with Xcode CLT installed:
#   rustup target add aarch64-apple-darwin x86_64-apple-darwin
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUST_RIG_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
DIST_DIR="$RUST_RIG_DIR/dist/macos"
APP_BUNDLE="$DIST_DIR/CleanRoom Guitar Rig.app"

mkdir -p "$DIST_DIR"

echo "[1/4] Building arm64 (Apple Silicon)..."
cargo build --manifest-path "$RUST_RIG_DIR/Cargo.toml" \
  --target aarch64-apple-darwin --release -p rig_standalone -p rig_plugin

echo "[2/4] Building x86_64 (Intel Mac)..."
cargo build --manifest-path "$RUST_RIG_DIR/Cargo.toml" \
  --target x86_64-apple-darwin --release -p rig_standalone -p rig_plugin

echo "[3/4] Assembling Universal .app bundle via lipo..."
rm -rf "$APP_BUNDLE"
mkdir -p "$APP_BUNDLE/Contents/MacOS" "$APP_BUNDLE/Contents/Resources"
cp "$SCRIPT_DIR/Info.plist" "$APP_BUNDLE/Contents/Info.plist"

lipo -create \
  "$RUST_RIG_DIR/target/aarch64-apple-darwin/release/cleanroom-guitar-rig" \
  "$RUST_RIG_DIR/target/x86_64-apple-darwin/release/cleanroom-guitar-rig" \
  -output "$APP_BUNDLE/Contents/MacOS/cleanroom-guitar-rig"
chmod +x "$APP_BUNDLE/Contents/MacOS/cleanroom-guitar-rig"

# Ad-hoc sign with audio-input entitlement (replace '-' with Developer ID for notarization)
codesign --force --deep --sign - --entitlements "$SCRIPT_DIR/entitlements.plist" "$APP_BUNDLE"

echo "[4/4] Assembling Universal VST3 & CLAP plugins..."
VST3_DIR="$DIST_DIR/CleanRoom Guitar Rig.vst3/Contents/MacOS"
CLAP_DIR="$DIST_DIR/CleanRoom Guitar Rig.clap/Contents/MacOS"
mkdir -p "$VST3_DIR" "$CLAP_DIR"

lipo -create \
  "$RUST_RIG_DIR/target/aarch64-apple-darwin/release/librig_plugin.dylib" \
  "$RUST_RIG_DIR/target/x86_64-apple-darwin/release/librig_plugin.dylib" \
  -output "$VST3_DIR/CleanRoom Guitar Rig"

cp "$VST3_DIR/CleanRoom Guitar Rig" "$CLAP_DIR/CleanRoom Guitar Rig"

echo "Done! macOS Universal artifacts ready in: $DIST_DIR"
