# AI Battlebot Driver Guide (`agy`, Fast Gemini API & Gemini Live 1)

`pc-radio` supports **three AI driving modes**, all sharing the same rock-solid safety daemon (`pc-radio daemon`), warm ~50 ms USB camera stream, hard weapon lock (`CH3 = 1000 µs` OFF), and physical FS-i6 **`SwD` UP** instant override.

---

## 0. One-Time Setup on the Pi 3B

Install `ffmpeg` (for the persistent warm ~50 ms camera stream) and the `google-genai` SDK:
```bash
cd ~/pc-radio && git pull
sudo apt-get install -y ffmpeg v4l-utils
source .venv/bin/activate
pip install -e ".[pi,ai]"
```

For **Mode B (`ai-drive`)** and **Mode C (`live-drive`)**, store your Gemini API key in a **local gitignored `.env` file** on the Pi (never commit `.env`!):
```bash
cat <<'EOF' > ~/pc-radio/.env
GEMINI_API_KEY=YOUR_API_KEY_HERE
EOF
chmod 600 ~/pc-radio/.env
```

---

## 1. Start the Safety Daemon (Terminal 1 — Always Required)

Keep **`SwD` UP** on your FS-i6 while powering on the robot, start the daemon (opens both the 50 Hz PPM link AND the persistent warm `320x240` camera stream!), then flip **`SwD` DOWN** when ready:

```bash
source ~/pc-radio/.venv/bin/activate
pc-radio daemon --arm-drive --max-move-s 1.5
```
* Confirm output prints **`Camera: WARM (320x240@15fps)`** — snaps now take **~50 ms** (~20 KB JPEG) instead of 2,000 ms (342 KB)!
* **Weapon safety:** CH3 is **hard-locked OFF (`1000 µs`)** unless you explicitly pass `--allow-weapon`.
* **Instant override:** Flip **`SwD` UP** on your FS-i6 (or press **`Ctrl-C`**) at any moment.

---

## 2. Mode C (Fastest & Continuous!): Gemini Live 1 (`pc-radio live-drive`)

Streams continuous live video (`1.5 fps`) over a persistent WebSocket to **`gemini-live-1`** (`v1beta`, `thinking_level="minimal"`) with `NON_BLOCKING` `set_drive` tool calls—so the robot **drives smoothly without stopping to think**, and you can even type live steering tweaks (`tighter circle!`, `reverse!`, `stop`) right in SSH while it drives:

```bash
source ~/pc-radio/.venv/bin/activate
pc-radio live-drive --goal "Drive the robot in a smooth continuous 360-degree circle around the blue hexapod without colliding or leaving the frame."
```
*(Uses `gemini-live-1` by default; pass `--model gemini-4-live` if you ever want the previous-generation Live model, or `--thinking low` for background reasoning.)*

---

## 3. Mode B (Fast Direct API Loop): `pc-radio ai-drive`

Bypasses coding-agent overhead and runs a stateless structured-JSON vision loop via **`gemini-helium`** (`thinking_level="minimal"` to override Helium's `high` default for low-latency steering) with **pipelined continuous driving** (keeps moving on the current curved arc while the next API call is in flight, protected by a fail-closed hold watchdog):

```bash
source ~/pc-radio/.venv/bin/activate
pc-radio ai-drive \
  --model gemini-helium \
  --thinking minimal \
  --goal "Drive the robot in a smooth 360-degree circle around the blue hexapod without hitting it or leaving the camera frame."
```
*(Add `--step-mode` if you want cautious stop-and-check bursts instead of continuous pipelining, or `--thinking low` / `--model gemini-4-neon` if you want deeper visual reasoning.)*

---

## 4. Mode A (Upgraded `agy` CLI): Curved Arcs + Chained Sequences + Warm Snaps

If driving via `agy` in Terminal 2 (`cd ~/pc-radio && source .venv/bin/activate && agy`), your warm daemon camera cuts every snapshot from 2.0 s to ~50 ms and shrinks uploads 15×, and `agy` can now execute **smooth curved arcs** and **multi-segment sequences**:

### Agent Tool Reference (Read by `agy`)
```bash
pc-radio status
pc-radio snap /tmp/battlebot_view.jpg
pc-radio move --throttle 0.85 --steering 0.45 --seconds 0.70 --snap /tmp/battlebot_view.jpg
pc-radio sequence --moves '[{"throttle":0.85,"steering":0.5,"seconds":0.6},{"throttle":0.85,"steering":0.3,"seconds":0.5}]' --snap /tmp/battlebot_view.jpg
pc-radio stop
```

### Visual Driving Rules for `agy`
1. **Verified Top-Down Kinematics (Camera is NOT Mirrored):**
   * `--steering` **`+`** (`+0.1` to `+1.0`) spins **CLOCKWISE (CW)** viewed from above (right turn from the robot's front wedge).
   * `--steering` **`-`** (`-0.1` to `-1.0`) spins **COUNTER-CLOCKWISE (CCW)** viewed from above (left turn from the robot's front wedge).
   * Always locate the robot's **front** (sloped wedge / colored front tape marker, or first forward displacement) before picking CW (`+`) vs. CCW (`-`)—never confuse steering sign with screen-left/screen-right!
   * **Measured turn rate:** `--throttle 0.0 --steering 0.85 --seconds 0.35` spins **~180°** (~500°/s). Use **gentle steering** (`±0.20` to `±0.45`) with `--throttle 0.70–0.90` for smooth curved arcs, and short `0.12–0.20 s` pulses for small spot-turns so you don't overshoot.
2. **Prefer Smooth Curved Arcs Over Micro-Taps:** Combine `--throttle` (0.7–0.9) and gentle `--steering` (±0.20 to ±0.45) for `0.40`–`0.80 s` arcs—or chain 2–3 segments with `pc-radio sequence`—so the robot glides smoothly instead of stuttering.
3. **Always Inspect After Each Action:** Read `/tmp/battlebot_view.jpg` after every `move --snap` / `sequence --snap`, stay clear of walls/obstacles/frame edges, never touch the weapon, and finish with `pc-radio stop`.
