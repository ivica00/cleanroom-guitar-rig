#!/usr/bin/env bash
# Build signed, 16 KB-aligned dual-ABI APK (arm64-v8a + x86_64) for CleanRoom Guitar Rig.
# Prerequisites:
#   rustup target add aarch64-linux-android x86_64-linux-android
#   cargo install cargo-ndk
#   ANDROID_HOME & ANDROID_NDK_HOME configured
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUST_RIG_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
JNI_LIBS="$SCRIPT_DIR/app/src/main/jniLibs"
DIST_DIR="$RUST_RIG_DIR/dist"

mkdir -p "$JNI_LIBS" "$DIST_DIR"

echo "[1/3] Building Rust DSP + UI + Oboe audio library for arm64-v8a & x86_64 (16 KB ELF alignment)..."
(
  cd "$RUST_RIG_DIR"
  CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384" \
  CARGO_TARGET_X86_64_LINUX_ANDROID_RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384" \
  cargo ndk \
    -t arm64-v8a \
    -t x86_64 \
    -P 27 \
    -o "$JNI_LIBS" \
    build -p rig_standalone --release
)

echo "[2/3] Bundling libc++_shared.so for both ABIs..."
if [[ -n "${ANDROID_NDK_HOME:-}" ]]; then
  for pair in "arm64-v8a:aarch64-linux-android" "x86_64:x86_64-linux-android"; do
    ABI="${pair%%:*}"
    TRIPLE="${pair##*:}"
    CXX_SHARED="$(find "$ANDROID_NDK_HOME/toolchains/llvm/prebuilt" -name 'libc++_shared.so' | grep "$TRIPLE" | head -n 1 || true)"
    if [[ -n "$CXX_SHARED" ]]; then
      mkdir -p "$JNI_LIBS/$ABI"
      cp -f "$CXX_SHARED" "$JNI_LIBS/$ABI/libc++_shared.so"
      echo "  Bundled $ABI/libc++_shared.so"
    else
      echo "ERROR: Could not locate libc++_shared.so for $TRIPLE in $ANDROID_NDK_HOME" >&2
      exit 1
    fi
  done
fi

echo "[3/3] Assembling signed release APK via Gradle..."
cd "$SCRIPT_DIR"
rm -f app/build/outputs/apk/release/*.apk
if [[ -x "./gradlew" ]]; then
  ./gradlew assembleRelease --no-daemon
else
  gradle assembleRelease --no-daemon
fi

APK_SRC="$SCRIPT_DIR/app/build/outputs/apk/release/app-release.apk"
if [[ ! -f "$APK_SRC" ]]; then
  APK_SRC="$(find "$SCRIPT_DIR/app/build/outputs/apk/release" -maxdepth 1 -name '*.apk' | head -n 1 || true)"
fi
if [[ -z "$APK_SRC" || ! -f "$APK_SRC" ]]; then
  echo "ERROR: No release APK produced!" >&2
  exit 1
fi

cp -f "$APK_SRC" "$DIST_DIR/CleanRoom-Guitar-Rig-android.apk"
echo "Done! Signed APK ready at: $DIST_DIR/CleanRoom-Guitar-Rig-android.apk"
