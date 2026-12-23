#!/usr/bin/env bash
# Setup script for Raspberry Pi (3B / 4 / Zero W / Zero 2 W) on Raspberry Pi OS Bookworm or Trixie.
# Installs pigpio (via apt if a candidate exists, otherwise builds v79 from source on Debian 13 Trixie),
# installs fswebcam for USB camera snapshots, creates .venv, and installs pc-radio.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "==> Updating apt and installing base packages (including prebuilt OpenCV + NumPy)..."
sudo apt-get update
sudo apt-get install -y python3-venv python3-full python3-opencv python3-numpy fswebcam ffmpeg v4l-utils

PIGPIO_CANDIDATE="$(apt-cache policy pigpio 2>/dev/null | awk '/Candidate:/ {print $2}')"
if [[ -n "${PIGPIO_CANDIDATE}" && "${PIGPIO_CANDIDATE}" != "(none)" ]]; then
    echo "==> Installing pigpio (${PIGPIO_CANDIDATE}) from apt..."
    sudo apt-get install -y pigpio python3-pigpio
else
    echo "==> No apt candidate for pigpio (Debian 13 Trixie) — building pigpio v79 from source..."
    sudo apt-get install -y build-essential wget python3-setuptools
    BUILD_DIR="$(mktemp -d)"
    trap 'sudo rm -rf "${BUILD_DIR}"' EXIT
    wget -qO "${BUILD_DIR}/pigpio.tar.gz" "https://github.com/joan2937/pigpio/archive/refs/tags/v79.tar.gz"
    tar -xzf "${BUILD_DIR}/pigpio.tar.gz" -C "${BUILD_DIR}"
    pushd "${BUILD_DIR}/pigpio-79" >/dev/null
    make -j"$(nproc)"
    sudo make install || {
        # Fallback if Python 3.13 setup.py install errors: install C daemon + libs directly
        sudo install -m 0755 pigpiod pigs pig2vcd /usr/local/bin/
        sudo cp -P libpigpio*.so* /usr/local/lib/
        sudo install -m 0644 pigpio.h pigpiod_if.h pigpiod_if2.h /usr/local/include/
    }
    sudo ldconfig
    popd >/dev/null

    echo "==> Creating systemd service for pigpiod..."
    sudo tee /etc/systemd/system/pigpiod.service >/dev/null <<'UNIT'
[Unit]
Description=Daemon required to control GPIO pins via pigpio
After=network.target

[Service]
Type=forking
ExecStart=/usr/local/bin/pigpiod -l
ExecStop=/bin/systemctl kill pigpiod
Restart=always

[Install]
WantedBy=multi-user.target
UNIT
    sudo systemctl daemon-reload
fi

echo "==> Enabling and starting pigpiod daemon..."
sudo systemctl enable --now pigpiod

echo "==> Creating Python virtual environment at ${REPO_DIR}/.venv..."
python3 -m venv --system-site-packages "${REPO_DIR}/.venv"
# shellcheck disable=SC1091
source "${REPO_DIR}/.venv/bin/activate"

echo "==> Installing pc-radio (with Pi + Gemini AI extras)..."
pip install --upgrade pip
pip install -e "${REPO_DIR}[pi,ai]"

echo "==> Verifying pigpiod connectivity..."
pc-radio check-pi

echo ""
echo "Setup complete! Activate the environment anytime with:"
echo "  source ${REPO_DIR}/.venv/bin/activate"
