#!/usr/bin/env bash
# Setup script for Raspberry Pi Zero W (Raspberry Pi OS Bookworm/Bullseye/Trixie)
# Installs pigpio daemon, creates a Python venv, and installs pc-radio.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "==> Updating apt and installing pigpio + python3-venv..."
sudo apt-get update
sudo apt-get install -y pigpio python3-pigpio python3-venv

echo "==> Enabling and starting pigpiod daemon..."
sudo systemctl enable --now pigpiod

echo "==> Creating Python virtual environment at ${REPO_DIR}/.venv..."
python3 -m venv --system-site-packages "${REPO_DIR}/.venv"
source "${REPO_DIR}/.venv/bin/activate"

echo "==> Installing pc-radio..."
pip install --upgrade pip
pip install -e "${REPO_DIR}[pi]"

echo "==> Verifying pigpiod connectivity..."
pc-radio check-pi

echo ""
echo "Setup complete! Next steps:"
echo "  1. Wire Pi GPIO 18 (Pin 12) --[330 Ohm]--> FS-i6 rear Mini-DIN Pin 2 (PPM_IN, Top-Right)"
echo "  2. Wire Pi GND     (Pin 14) -------------> FS-i6 rear Mini-DIN Outer Metal Shield (GND)"
echo "  3. On FS-i6: System Setup -> Trainer mode -> ON (assign e.g. SwD)"
echo "  4. KEEP ROBOT POWERED OFF and run: source .venv/bin/activate && pc-radio bench-test --channel steering"
