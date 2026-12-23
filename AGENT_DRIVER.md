# AI Battlebot Driver Guide (Local Closed-Loop Skills, Gemini Live 1 & `agy`)

`pc-radio` runs a 3-layer hierarchical architecture on the Raspberry Pi 3B:

1. **Exact 20 ms Frame-Counted PPM (`pigpio_ppm.py`):** 2-frame DMA bursts (`~40–80 ms` crash cutoff) packing individually stepped frames so turn pulses have exact 20 ms resolution with zero ±40 ms jitter.
2. **Local Closed-Loop Motion Skills & Low-Latency V4L2 Vision (`camera.py`, `vision_guard.py`, `motion_skills.py`):** OpenCV V4L2 capture (`CAP_PROP_BUFFERSIZE=1`), `<5 ms` isotropic 4:3 NumPy/OpenCV tracking, visual MAD settle gating (`~120–180 ms`), and 6 general-purpose closed-loop motion skills inside `pc-radio daemon`.
3. **Visual Pilot (`live-drive` on `gemini-live-1` or `agy` CLI):** Plans spatial goals directly from a `640×480` Visual Grounding HUD (`0.0–1.0` grid, `[0.12..0.88]` safe box, heading arrow, active waypoints, keepouts) instead of outputting raw motor PWM.

---

## 0. One-Time Setup on the Pi 3B

Install prebuilt ARM64 OpenCV + NumPy via **`apt`** (never `pip` on a Pi 3B!) and `google-genai`:
```bash
cd ~/pc-radio && git pull
sudo apt-get update
sudo apt-get install -y python3-opencv python3-numpy ffmpeg v4l-utils fswebcam
source .venv/bin/activate
pip install -e ".[pi,ai]"
```
*(Ensure `.venv` uses `--system-site-packages`—running `./scripts/setup_pi.sh` handles this automatically.)*

Store your Gemini API key in a **local gitignored `.env` file** on the Pi (never commit `.env`!):
```bash
cat <<'EOF' > ~/pc-radio/.env
GEMINI_API_KEY=YOUR_API_KEY_HERE
EOF
chmod 600 ~/pc-radio/.env
```

---

## 1. Start the Safety Daemon (Terminal 1 — Always Required)

Keep **`SwD` UP** on your FS-i6 while powering on the robot, start the daemon, then flip **`SwD` DOWN** when ready:
```bash
source ~/pc-radio/.venv/bin/activate
pc-radio daemon --arm-drive --max-move-s 1.5
```
* Confirm `Camera: WARM [opencv: ...]` and `Throttled: 0x0`.
* **Weapon safety:** CH3 stays **hard-locked OFF (`1000 µs`)** unless you explicitly pass `--allow-weapon`.
* **Instant override:** Flip **`SwD` UP** on your FS-i6 (or press **`Ctrl-C`**) at any moment.

---

## 2. Staged Bench-to-Floor Checks (Terminal 2)

```bash
source ~/pc-radio/.venv/bin/activate

# Stage 1 (Robot OFF): verify FPS >= 20, tracker < 10 ms, 0 DMA underruns, and inspect HUD
pc-radio camera-bench --seconds 5
pc-radio track-check          # writes 640x480 HUD preview to /tmp/battlebot_hud.jpg

# Stage 2 (Robot ON, SwD DOWN): 4-pulse CW/CCW + out/back floor calibration
pc-radio calibrate

# Stage 3-4 (No VLM): verify single skills & multi-waypoint navigation directly
pc-radio skill turn-to --deg 0
pc-radio skill drive-to --x 0.72 --y 0.65
pc-radio skill waypoints --points "0.75,0.65;0.75,0.28;0.30,0.28;0.30,0.65" --keepout 0.55,0.45,0.14
```

---

## 3. Gemini Live 1 Pilot (`pc-radio live-drive`)

Streams the `640×480` Visual Grounding HUD at `1.0 FPS` to **`gemini-live-1`** (`v1beta`, default `--thinking medium` with background reasoning, `NON_BLOCKING` skills, anti-hijack keepout masking, Gemini-seeded `locate_robot`, and `proactive_video=False`):
```bash
source ~/pc-radio/.venv/bin/activate
pc-radio live-drive \
  --hud-server \
  --goal "Drive the black robot in a smooth 360-degree circle around the blue hexapod without colliding or leaving the frame."
```
* **Optional Bird's-Eye Warp for Angled Cameras:** Run `pc-radio calibrate-warp` (inspect `/tmp/warp_grid.jpg`), then `pc-radio calibrate-warp --corners "TL;TR;BR;BL"` to flatten an angled tripod camera into a 1:1 top-down map.
* **Live Audience Web Dashboard (`--hud-server`, port `8080`):** Watch the `640×480` HUD, Gemini transcripts, and active skills in any LAN browser (`http://<pi-host>:8080`) and send live operator redirects or E-STOP directly from the page.
* **Live Gemini Voice (`--audio-out`):** Plays Gemini's 24 kHz voice commentary out the Pi speaker (`aplay`/`paplay`/`play`) with instant barge-in flush.
* **Zero-Tape / Pure-Gemini Modes:** Pass `--marker-color none` for zero-tape Gemini-seeded + motion-delta tracking, or `--pure-gemini` to compare pure open-loop VLM control (`turn_by` + `move_relative` only) against closed-loop skills.
* If the robot leaves camera view (`target_lost` / `BOT:LOST`), the prompt and skill result instruct Gemini to backtrack via `move_relative` until back on the HUD.

---

## 4. Interactive `agy` CLI Tool Reference

When driving from `agy` (`cd ~/pc-radio && source .venv/bin/activate && agy`), prefer the local closed-loop skills and the `640×480` HUD preview over raw PWM guesses:

```bash
pc-radio status
pc-radio track-check                                    # prints JSON pose + writes /tmp/battlebot_hud.jpg
pc-radio calibrate                                      # 4-pulse carpet calibration
pc-radio skill turn-to --deg 90
pc-radio skill turn-by --deg -45
pc-radio skill drive-to --x 0.72 --y 0.30 --keepout 0.55,0.45,0.14
pc-radio skill waypoints --points "0.75,0.65;0.75,0.28;0.30,0.28;0.30,0.65" --keepout 0.55,0.45,0.14
pc-radio skill move-rel --distance -0.15
pc-radio skill cancel
pc-radio stop
```
* **HUD coordinate conventions:** `x ∈ [0..1]` left→right, `y ∈ [0..1]` top→bottom, safe box `[0.12..0.88]`. Heading: `0°=right`, `+90°=down`, `-90°=up`, `±180°=left`; `+` = CW, `-` = CCW.
* Always inspect `/tmp/battlebot_hud.jpg` after each skill when verifying progress, never touch the weapon, and end with `pc-radio stop`.
