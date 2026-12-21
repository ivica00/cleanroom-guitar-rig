#!/usr/bin/env bash
# Build signed/unsigned arm64-v8a APK for CleanRoom Guitar Rig (99% Rust + thin GameActivity shell).
# Prerequisites:
#   rustup target add aarch64-linux-android
#   cargo install cargo-ndk
#   ANDROID_HOME & ANDROID_NDK_HOME configured
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUST_RIG_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
JNI_LIBS="$SCRIPT_DIR/app/src/main/jniLibs"

mkdir -p "$JNI_LIBS"

echo "[1/2] Building Rust DSP + UI + Oboe audio library for arm64-v8a (16 KB ELF alignment)..."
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

# Bundle libc++_shared.so required by Oboe shared-stdcxx
if [[ -n "${ANDROID_NDK_HOME:-}" ]]; then
  CXX_SHARED="$(find "$ANDROID_NDK_HOME/toolchains/llvm/prebuilt" -name 'libc++_shared.so' | grep 'aarch64-linux-android' | head -n 1 || true)"
  if [[ -n "$CXX_SHARED" ]]; then
    cp "$CXX_SHARED" "$JNI_LIBS/arm64-v8a/"
  fi
fi

echo "[2/2] Assembling Android APK via Gradle..."
cd "$SCRIPT_DIR"
gradle assembleRelease || ./gradlew assembleRelease
echo "Done! APK output: $SCRIPT_DIR/app/build/outputs/apk/release/"
