#!/usr/bin/env bash
# Build Universal macOS .app (Apple Silicon arm64 + Intel x86_64) + Universal VST3 / CLAP.
# Run on macOS with Xcode CLT installed:
#   rustup target add aarch64-apple-darwin x86_64-apple-darwin
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUST_RIG_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
DIST_DIR="$RUST_RIG_DIR/dist/macos"
APP_BUNDLE="$DIST_DIR/CleanRoom Guitar Rig.app"
VST3_BUNDLE="$DIST_DIR/CleanRoom Guitar Rig.vst3"
CLAP_BUNDLE="$DIST_DIR/CleanRoom Guitar Rig.clap"
VERSION="${APP_VERSION:-3.1.0}"
VERSION_CLEAN="${VERSION#v}"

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
printf 'APPL????' > "$APP_BUNDLE/Contents/PkgInfo"

lipo -create \
  "$RUST_RIG_DIR/target/aarch64-apple-darwin/release/cleanroom-guitar-rig" \
  "$RUST_RIG_DIR/target/x86_64-apple-darwin/release/cleanroom-guitar-rig" \
  -output "$APP_BUNDLE/Contents/MacOS/cleanroom-guitar-rig"
chmod +x "$APP_BUNDLE/Contents/MacOS/cleanroom-guitar-rig"
if ! lipo -verify_arch arm64 x86_64 "$APP_BUNDLE/Contents/MacOS/cleanroom-guitar-rig"; then
  echo "ERROR: standalone app is not a universal arm64/x86_64 binary" >&2
  exit 1
fi

# Ad-hoc sign with audio-input entitlement (replace '-' with Developer ID for notarization)
codesign --force --deep --sign - --entitlements "$SCRIPT_DIR/entitlements.plist" "$APP_BUNDLE"

echo "[4/4] Assembling Universal VST3 & CLAP bundles..."
rm -rf "$VST3_BUNDLE" "$CLAP_BUNDLE"
mkdir -p "$VST3_BUNDLE/Contents/MacOS" "$VST3_BUNDLE/Contents/Resources"
mkdir -p "$CLAP_BUNDLE/Contents/MacOS" "$CLAP_BUNDLE/Contents/Resources"

lipo -create \
  "$RUST_RIG_DIR/target/aarch64-apple-darwin/release/librig_plugin.dylib" \
  "$RUST_RIG_DIR/target/x86_64-apple-darwin/release/librig_plugin.dylib" \
  -output "$VST3_BUNDLE/Contents/MacOS/CleanRoom Guitar Rig"
if ! lipo -verify_arch arm64 x86_64 "$VST3_BUNDLE/Contents/MacOS/CleanRoom Guitar Rig"; then
  echo "ERROR: VST3 is not a universal arm64/x86_64 binary" >&2
  exit 1
fi
chmod +x "$VST3_BUNDLE/Contents/MacOS/CleanRoom Guitar Rig"

cp "$VST3_BUNDLE/Contents/MacOS/CleanRoom Guitar Rig" "$CLAP_BUNDLE/Contents/MacOS/CleanRoom Guitar Rig"
chmod +x "$CLAP_BUNDLE/Contents/MacOS/CleanRoom Guitar Rig"

printf 'BNDL????' > "$VST3_BUNDLE/Contents/PkgInfo"
cat > "$VST3_BUNDLE/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>CleanRoom Guitar Rig</string>
    <key>CFBundleIdentifier</key>
    <string>com.cleanroom-dsp.guitar-rig.vst3</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>CleanRoom Guitar Rig</string>
    <key>CFBundlePackageType</key>
    <string>BNDL</string>
    <key>CFBundleShortVersionString</key>
    <string>${VERSION_CLEAN}</string>
    <key>CFBundleSignature</key>
    <string>????</string>
    <key>CFBundleVersion</key>
    <string>${VERSION_CLEAN}</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
EOF

printf 'BNDL????' > "$CLAP_BUNDLE/Contents/PkgInfo"
cat > "$CLAP_BUNDLE/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>CleanRoom Guitar Rig</string>
    <key>CFBundleIdentifier</key>
    <string>com.cleanroom-dsp.guitar-rig.clap</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>CleanRoom Guitar Rig</string>
    <key>CFBundlePackageType</key>
    <string>BNDL</string>
    <key>CFBundleShortVersionString</key>
    <string>${VERSION_CLEAN}</string>
    <key>CFBundleSignature</key>
    <string>????</string>
    <key>CFBundleVersion</key>
    <string>${VERSION_CLEAN}</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
EOF

codesign --force --deep --sign - "$VST3_BUNDLE"
codesign --force --deep --sign - "$CLAP_BUNDLE"

echo "Done! macOS Universal artifacts ready in: $DIST_DIR"
