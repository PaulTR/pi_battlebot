---
name: pc-radio-field-ops
description: >-
  Field deployment, staged hardware verification, perspective warp calibration,
  and troubleshooting runbook for pc-radio on Raspberry Pi + FlySky FS-i6 +
  Gemini Live 1. Use when deploying updates to a Pi, diagnosing camera/PPM/tracking
  issues, calibrating bird's-eye floor warp, or running staged robot floor tests.
---

# `pc-radio` Field Operations & Troubleshooting Runbook

Use this staged workflow whenever bringing up a Pi, pulling new changes, or diagnosing real-world driving behavior. Never jump straight to full Live API driving before verifying lower layers.

## 1. Pi Update & Dependency Check

```bash
cd ~/pc-radio && git pull
sudo apt-get update && sudo apt-get install -y python3-opencv python3-numpy ffmpeg v4l-utils fswebcam
source .venv/bin/activate
pip install -e ".[pi,ai]"
pc-radio check-pi
```

- **Expected `pc-radio check-pi` output:** `pigpiod` connected, `vcgencmd get_throttled` == `0x0` (HEALTHY), and OpenCV + NumPy detected.
- **If `.venv` cannot see `cv2`/`numpy`:** Recreate with `--system-site-packages` (never `pip install opencv-python` on Pi 3B):
  ```bash
  rm -rf .venv && python3 -m venv --system-site-packages .venv
  source .venv/bin/activate && pip install -e ".[pi,ai]"
  ```

## 2. Staged Verification Sequence

### Terminal 1 — Safety Daemon (Start with Robot OFF / FS-i6 `SwD` UP)
```bash
cd ~/pc-radio && source .venv/bin/activate
pc-radio daemon --arm-drive --max-move-s 1.5
```
Confirm `Camera: WARM [opencv: ...]` and `Throttled: 0x0`.

### Terminal 2 — Stage 1: Camera, Tracker & Optional Bird's-Eye Warp (Robot OFF)
```bash
cd ~/pc-radio && source .venv/bin/activate
pc-radio camera-bench --seconds 5
pc-radio track-check
```
- **Pass gates:** `measured_fps >= 20`, `tracker_p95_ms < 10`, `dma_underruns == 0`, `throttled == "0x0"`.
- **Optional 4-point bird's-eye warp (for angled tripod cameras):**
  ```bash
  pc-radio calibrate-warp                          # writes /tmp/warp_grid.jpg (0.1..0.9 grid)
  pc-radio calibrate-warp --corners "TL;TR;BR;BL"  # writes /tmp/warp_result.jpg & /tmp/battlebot_warp.json
  # pc-radio calibrate-warp --clear                # revert to raw angled view
  ```
- Inspect `/tmp/warp_grid.jpg`, `/tmp/warp_result.jpg`, or `/tmp/battlebot_hud.jpg` over `scp` from a laptop (`ssh-keygen -R <pi-host>` if Pi SD card was reflashed).

### Terminal 2 — Stage 2–3: Floor Calibration & Local Skills (Robot ON, `SwD` DOWN)
```bash
pc-radio calibrate
pc-radio skill turn-to --deg 0
pc-radio skill drive-to --x 0.72 --y 0.65
pc-radio skill waypoints --points "0.75,0.68;0.75,0.26;0.28,0.26;0.28,0.68" --keepout 0.55,0.45,0.14
# Zero-tape / Gemini-seeded check:
pc-radio skill locate --x 0.50 --y 0.70 --heading 0
pc-radio skill --marker-color none turn-by --deg 90
pc-radio skill --marker-color none move-rel --distance -0.15
```
- **Pass gates:** CW/CCW calibration symmetric within ~25%, straight drift near `0°` (zero split-turn frame lag), `turn-to` within `±12°` in ≤4 pulses, `drive-to` within `0.06` radius.

### Terminal 2 — Stage 4: Gemini Live 1 Pilot (`pc-radio live-drive`)
```bash
pc-radio live-drive \
  --hud-server \
  --goal "Drive around the obstacle in the center and return to your starting spot without colliding or leaving the frame."
```
- Open `http://<pi-host>:8080` in a LAN browser for live HUD streaming, Gemini transcripts, operator redirects, and browser E-STOP.
- Useful toggles: `--marker-color none` (zero tape), `--audio-out` (24 kHz voice via `aplay`/`paplay`/`play`), `--pure-gemini` (open-loop teaching comparison), `--thinking minimal` (lowest latency).

## 3. Rapid Diagnostic Cheatsheet

| Symptom | Root Cause & Fix |
| :--- | :--- |
| Pi reboots or `get_throttled != 0x0` | Under-voltage brownout; use a 5.1 V / 3.0–3.5 A power supply. |
| Black/dark frames from USB webcam | MJPG decoder bug or low exposure; verify `v4l2-ctl --list-formats-ext`, check `brightness=80, gain=20, backlight_compensation=1`, or test `YUYV`. |
| CH1/CH2 work on FS-i6 LCD, CH3 stuck `-100%` | FS-i6 `Functions -> Throttle hold` is ON on `SwD`; turn Throttle hold OFF and **hold `CANCEL` 2 s** to save. |
| Noisy/jumping channels on FS-i6 LCD | High-resistance ground (>2 Ω) on S-Video outer shield to Pi Pin 39 GND; reseat/tighten ground connection. |
| Split-turn lag in calibration (`CCW` small, `Straight` huge drift) | Stale buffered frames; ensure `daemon` uses `opencv` V4L2 backend (`CAP_PROP_BUFFERSIZE=1`) and `wait_until_settled()`. |
| Tracker jumps to a stationary obstacle | Ensure Gemini passes `keepout_circles` (or call `locate_robot(x, y, heading_deg)` to re-seed); check `/tmp/battlebot_hud.jpg`. |
| Corridors pinched on angled tripod | Run `pc-radio calibrate-warp` to flatten perspective into a true 1:1 top-down map. |
| `pc-radio` CLI missing new flags after edit | Run `git pull` on Pi (and `pip install -e ".[pi,ai]"` if entrypoints changed). |
