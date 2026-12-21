#!/usr/bin/env bash
# 1-Click Low-Latency Audio & Pedalboard Setup for Raspberry Pi 5 (Raspberry Pi OS Bookworm/Trixie)
#
# Configures:
#   1. Real-time audio thread permissions (/etc/security/limits.d/99-cleanroom-audio.conf)
#   2. PipeWire low-latency quantum (64 frames @ 48 kHz ~= 1.33 ms block, ~4-5 ms RT!)
#   3. Performance CPU governor so Cortex-A76 doesn't throttle during low-buffer DSP
#   4. Installs `cleanroom-guitar-rig` binary & desktop entry (+ optional headless/kiosk systemd service)
#
# Usage:
#   sudo ./rpi5-setup.sh [--binary /path/to/cleanroom-guitar-rig] [--mode desktop|kiosk|headless]
set -euo pipefail

BIN_PATH="./cleanroom-guitar-rig"
MODE="desktop"
TARGET_USER="${SUDO_USER:-$USER}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --binary) BIN_PATH="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

echo "=== CleanRoom Guitar Rig — Raspberry Pi 5 Setup (user=$TARGET_USER, mode=$MODE) ==="

# 1. Install binary + desktop shortcut if present
if [[ -f "$BIN_PATH" ]]; then
  install -m 0755 "$BIN_PATH" /usr/local/bin/cleanroom-guitar-rig
  echo "[OK] Installed /usr/local/bin/cleanroom-guitar-rig"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/cleanroom-guitar-rig.desktop" ]]; then
  install -m 0644 "$SCRIPT_DIR/cleanroom-guitar-rig.desktop" /usr/share/applications/cleanroom-guitar-rig.desktop
fi

# 2. Real-time SCHED_FIFO limits for audio group
usermod -aG audio "$TARGET_USER" || true
cat >/etc/security/limits.d/99-cleanroom-audio.conf <<'EOF'
@audio   -  rtprio     95
@audio   -  memlock    unlimited
@audio   -  nice      -19
EOF
echo "[OK] Configured RT audio limits (/etc/security/limits.d/99-cleanroom-audio.conf)"

# 3. PipeWire 48 kHz / 64-frame low-latency drop-in for TARGET_USER
USER_HOME="$(eval echo "~$TARGET_USER")"
PW_CONF_DIR="$USER_HOME/.config/pipewire/pipewire.conf.d"
mkdir -p "$PW_CONF_DIR"
cat >"$PW_CONF_DIR/99-cleanroom-lowlatency.conf" <<'EOF'
context.properties = {
    default.clock.rate          = 48000
    default.clock.allowed-rates = [ 44100 48000 96000 ]
    default.clock.quantum       = 64
    default.clock.min-quantum   = 32
    default.clock.max-quantum   = 256
}
EOF
chown -R "$TARGET_USER:$TARGET_USER" "$USER_HOME/.config/pipewire"
echo "[OK] Configured PipeWire low-latency quantum = 64 @ 48 kHz"

# 4. CPU Governor -> performance (prevents ARM frequency-scaling audio clicks)
for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
  if [[ -w "$gov" ]]; then
    echo performance >"$gov" || true
  fi
done
echo "[OK] Set CPU governor to 'performance'"

# 5. Optional systemd service for Headless Pedalboard or Touchscreen Kiosk
if [[ "$MODE" == "headless" ]]; then
  cat >/etc/systemd/system/cleanroom-guitar-rig.service <<EOF
[Unit]
Description=CleanRoom Guitar Rig Headless Pedalboard (DSP + MIDI + Web Remote)
After=sound.target network-online.target

[Service]
User=$TARGET_USER
Group=audio
LimitRTPRIO=95
LimitMEMLOCK=infinity
ExecStart=/usr/local/bin/cleanroom-guitar-rig --headless --driver alsa --web-port 8080
Restart=on-failure
RestartSec=2

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
  systemctl enable --now cleanroom-guitar-rig.service
  echo "[OK] Enabled headless pedalboard systemd service (Web Remote on port 8080)"
elif [[ "$MODE" == "kiosk" ]]; then
  AUTOSTART_DIR="$USER_HOME/.config/autostart"
  mkdir -p "$AUTOSTART_DIR"
  cat >"$AUTOSTART_DIR/cleanroom-kiosk.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=CleanRoom Guitar Rig Kiosk
Exec=/usr/local/bin/cleanroom-guitar-rig --kiosk --web-port 8080
EOF
  chown -R "$TARGET_USER:$TARGET_USER" "$AUTOSTART_DIR"
  echo "[OK] Enabled touchscreen kiosk autostart"
fi

echo "=== Setup complete! Reboot once so audio group RT permissions take effect. ==="
