# `pc-radio` — Raspberry Pi Zero W → FlySky FS-i6 Battlebot Controller Guide

This guide documents the complete, bench-verified hardware wiring, FlySky FS-i6 configuration, Raspberry Pi Zero W setup, and SSH teleop workflow for controlling a **Turnabot Malenki-HV** (AFHDS 2A) combat robot from a Raspberry Pi Zero W—and preparing it for autonomous camera/AI control.

---

## 1. Bill of Materials (BoM)

| Qty | Component | Exact Model / Source | Role & Notes |
| :---: | :--- | :--- | :--- |
| 1 | **S-Video Trainer Cable** | 4-pin Mini-DIN male-to-male S-Video cable — [Amazon (`B0DXPJD6SW`)](https://www.amazon.com/dp/B0DXPJD6SW) | Verified wired outer metal shield (`GND`) isolated from all 4 inner pins; cutting in half yields 2 pigtails |
| 1 | **Protection Resistor** | **360 Ω** 1/4 W *(Orange–Blue–Brown; any 220 Ω–1 kΩ works)* | Series current-limiting protection between Pi GPIO 18 and FS-i6 `PPM_IN` |
| 1 | **Single-Board Computer** | **Raspberry Pi Zero W** *(with soldered 40-pin GPIO header + 5 V micro-USB power supply)* | Runs Raspberry Pi OS Lite (32-bit), `pigpiod` DMA PPM generator, and `pc-radio` |
| 1 | **microSD Card** | **8 GB+** microSD card | Holds Raspberry Pi OS Lite (~2.5 GB used) + `pc-radio` |
| 1 | **Transmitter** | **FlySky FS-i6** *(classic black button model, with 4× AA batteries)* | Accepts 3.3 V PPM on rear Trainer port and broadcasts AFHDS 2A; **`SwD`** acts as instant physical override *(Note: the white touchscreen `FS-i6S` lacks Trainer `PPM_IN` in stock firmware)* |
| 1 | **Robot Receiver / ESC** | [Turnabot Malenki-HV](https://www.turnabot.com/shop/electronics-4/malenki-hv-47) *(AFHDS 2A)* | Integrated combat robot receiver + dual brushed drive ESCs (CH1/CH2) + weapon (CH3, `-100%` = OFF) |
| 1 set | **Jumper Wires / Breadboard** | Female-to-male DuPont jumper wires *(or solder + heatshrink)* + electrical tape | Connects Pi Pin 12 & Pin 39 cleanly and insulates the 3 unused cable wires |

*(Optional bench tool: a basic digital multimeter in `Ω` mode is strongly recommended to verify shield continuity and map wire colors before powering on.)*

---

## 2. Cable Testing & Wiring (With Resistor)

### A. Verifying an S-Video Cable Before Cutting
Use a multimeter in **Resistance (`Ω`) mode** (`0.00` = connected, `0.L` = open):
1. **Shield continuity (End A metal shroud ↔ End B metal shroud):** Must read **`~0.00 Ω`** (confirms the outer metal barrel is wired internally).
2. **No ground shorts (metal shroud ↔ all 4 inner pins):** Must read **`0.L`** on all 4 pins (avoids cheap S-Video cables that short the shield to internal pins).
3. **No pin-to-pin shorts:** Every pair of the 4 inner pins must read **`0.L`**.

### B. Verified Wire Map & Resistor Connection
With the cable cut in half and plugged into the back of the **FlySky FS-i6** (flat side of the molded plug facing **DOWN**, black rectangular plastic key at **TOP**):

| Cable Wire | FS-i6 Function | Connection on Raspberry Pi Zero W |
| :--- | :--- | :--- |
| **`BLACK`** | **`PPM_IN`** *(verified)* | ── **`[360 Ω resistor]`** ──► **Physical Pin 12 (`GPIO 18`)** |
| **Bare braided shield** | **`GND`** *(outer metal barrel)* | ──────────────────────────► **Physical Pin 39 (`GND`)** *(or Pin 14; keep tight `< 2 Ω`)* |
| **`RED`** | `PPM_OUT` *(verified via `pigpio`)* | Tape off individually (unused) |
| **`GREEN`** | Rear port UART | Tape off individually (unused) |
| **`WHITE`** | Rear port UART | Tape off individually (unused) |

#### Pi Zero W 40-Pin Header Reference
Lay the Pi Zero W flat with **components UP**, **microSD card slot on the LEFT**, **USB/HDMI ports along the BOTTOM**, and the **40-pin header along the TOP edge**:

```text
  [microSD side]   Outer/Top Row (even pins, count from LEFT):
                   1   2   3   4   5  [6]
                   o   o   o   o   o   ●   o  ...  o   o
                   2   4   6   8  10  12          38  40
                  5V  5V  GND       GPIO18
                                       ▲
            BLACK ──[360 Ω]────────────┘

                   Inner/Bottom Row (odd pins):
                   o   o   o   o   o   o   o  ...  ●   (Pin 39 = GND, last inner pin on RIGHT)
                   1   3   5   7   9  11          39
                                                   ▲
            BARE SHIELD (GND) ─────────────────────┘
```

> **Quick wiring sanity check:** Both the Pi Zero W and the FS-i6 MCU run native **3.3 V** logic (no level shifter needed). Keep the bare ground wire snug—a loose high-resistance ground (~25 Ω+) causes noisy/jumping channels.

---

## 3. Verified Factory FS-i6 PPM Timing

Captured directly from the FS-i6's own `PPM_OUT` (`RED` wire in `Student mode`) using `pigpio`:
* **Channels:** `6` (stock FS-i6 Trainer Mode forwards **CH1–CH4**)
* **Polarity:** **NEGATIVE** (`positive_polarity = false` — idles **HIGH** at 3.3 V with **`400 µs` LOW** separator pulses)
* **Frame Length:** **`20,000 µs`** (20.0 ms / 50.0 Hz exact)

These verified values are stored in [configs/combat_bot.toml](configs/combat_bot.toml).

---

## 4. FlySky FS-i6 Controller Settings

> **Important FlySky UI Rule:** After changing any setting in a menu, **HOLD `CANCEL` (~2 seconds) until it beeps** to save. A short tap discards your changes!

### A. Bind the FS-i6 to the Turnabot Malenki-HV
*(Keep the weapon blade removed/mechanically locked and wheels off the bench.)*
1. Turn FS-i6 on → **Hold `OK`** → **`System`** *(controller icon)* → **`RX setup`** → **`AFHDS 2A`** → set **`ON`** → **HOLD `CANCEL`** to save.
2. Turn **OFF** the FS-i6 (and any other FlySky radios nearby).
3. Power **ON** the robot and wait **~90 seconds** until the Malenki-HV's **blue LED starts flashing** (automatic bind mode—there is no bind button on the Malenki-HV).
4. **Press and HOLD `BIND KEY`** (bottom-left button on the FS-i6) while flipping the FS-i6 power switch **ON** (`RXBinding...`).
5. Wait for the Malenki-HV blue LED to turn **SOLID**, release `BIND KEY`, then power-cycle both the robot and FS-i6.

### B. Fix Motor Buzzing & Drive Direction
* **Silence neutral buzzing:** Use the **physical vertical trim switch** directly to the left of the right stick (**CH2**) and click it until the drive motors are completely silent with hands off the sticks.
* **Reverse forward/backward:** **Hold `OK`** → **`Functions`** *(wrench icon)* → **`Reverse`** → press `OK` to highlight **`Ch2`** → set **`Rev`** → **HOLD `CANCEL`** to save. *(Re-adjust the CH2 trim switch if buzzing returns after reversing.)*

### C. Enable Trainer Mode & Unlock CH3 Weapon
1. **Enable Trainer Mode:** **Hold `OK`** → **`System`** *(controller icon)* → **`Trainer mode`**:
   - Set Mode to **`ON`**.
   - Assign Switch to **`SwD`** *(top-right 2-position switch)*.
   - **HOLD `CANCEL`** until it beeps to save.
   - **Switch behavior:**
     - **`SwD` UP** = **Manual FS-i6 sticks** (`Not engaged` — acts as an instant <10 ms physical E-stop / override).
     - **`SwD` DOWN** = **Pi Zero W controls CH1–CH4** (`Engaged`).
2. **Disable Throttle Hold *(critical so CH3 weapon works!)*:**
   - Go to **`Functions`** → **`Throttle hold`** → set to **`OFF`** → **HOLD `CANCEL`** to save.
   - *(On many FS-i6 units, `SwD` is pre-assigned to Throttle Hold—if left ON, flipping `SwD` DOWN locks CH3 at `-100%` even while CH1/CH2 work!)*
3. **Live Channel Monitor:** Open **`Functions` → `Display`** to watch CH1–CH6 bars move live during bench tests (with the robot battery unplugged).

### D. Silencing the 1-Minute Idle Beep
Stock FS-i6 firmware hardcodes a 1-minute inactivity alarm that cannot be turned off in menus:
* **No-mod workaround:** While **`SwD` is DOWN**, your physical sticks are ignored by the robot—nudging a stick or twisting `VrA`/`VrB` resets the timer silently.
* **Permanent muffler:** Remove the 4 back screws and place a small piece of electrical tape over the pinhole on the round black piezo buzzer.

---

## 5. Raspberry Pi Zero W Setup & Deployment

### A. Flash & Connect
1. Flash **Raspberry Pi OS Lite (32-bit)** onto an 8 GB+ microSD card using Raspberry Pi Imager *(Pi Zero W is 32-bit ARMv6—64-bit OS will not boot)*.
2. In Imager's **OS Customisation**, set:
   - **Hostname:** `battlebot` *(or any hostname you prefer)*
   - **Username & Password:** your choice *(referenced below as `<user>`)*
   - **Wi-Fi:** 2.4 GHz SSID & password *(Pi Zero W has no 5 GHz radio)*
   - **SSH:** Enabled
3. Wait ~2–3 minutes on first boot, then connect using **`battlebot.local`** or **`battlebot.lan`** (or the Pi's LAN IP from your router).

### B. Copy Code from Mac & Install on Pi
From inside your local `pc-radio` repo folder on your Mac:
```bash
rsync -av --exclude '.venv' --exclude '__pycache__' --exclude '.pytest_cache' \
  ./ <user>@battlebot.lan:~/pc-radio/
```

SSH into the Pi and run the one-time setup script:
```bash
ssh <user>@battlebot.lan
cd ~/pc-radio
./scripts/setup_pi.sh
```
This installs `pigpio`, enables `pigpiod`, creates `.venv`, installs `pc-radio` in editable mode, and verifies `pc-radio check-pi`.

### C. Bench-Test Before Connecting the Robot Battery
With the **robot battery disconnected**, FS-i6 on **`Functions → Display`**, and **`SwD` DOWN**:
```bash
source ~/pc-radio/.venv/bin/activate
pc-radio check-pi
pc-radio bench-test --channel steering --step-seconds 1
pc-radio bench-test --channel throttle --step-seconds 1
pc-radio bench-test --channel weapon --step-seconds 1
```
Confirm CH1 and CH2 sweep `-100% ↔ +100%`, CH3 starts at **`-100%`** (`1000 µs` OFF), sweeps to `+100%`, and snaps immediately back to **`-100%`**, and all channels park cleanly at `0% / 0% / -100%` on exit.

---

## 6. Driving with `pc-radio teleop`

Start teleop over SSH:
```bash
source ~/pc-radio/.venv/bin/activate
pc-radio teleop
```

### Controls
| Key(s) | Action |
| :--- | :--- |
| **`SPACE`** or **`ESC`** | **INSTANT LATCHED E-STOP** (drive → `0%`, weapon → `-100%` OFF immediately) |
| **`r`** | Reset latched E-STOP → `DISARMED` |
| **`1`** / **`0`** | **Arm Drive** (weapon stays safe) / **Disarm All** |
| **`2`** / **`3`** | **Arm Weapon** *(requires drive armed & weapon OFF)* / **Disarm Weapon** |
| **`o`** / **`p`** *(or `k`)* | **Weapon ON** / **Weapon OFF** (instant drop to `-100%` / `1000 µs`) |
| **`W` / `S`** or **`↑` / `↓`** | Forward / Backward (default **100%** speed, `180 ms` nimble pulse per tap) |
| **`A` / `D`** or **`←` / `→`** | Turn Left / Right (default **85%** speed, `120 ms` nimble pulse per tap) |
| **`x`** | Instant Drive Stop (keeps drive armed) |
| **`-`** / **`+`** | Decrease / Increase **Throttle** speed by **5%** |
| **`,`** / **`.`** *(or `<` / `>`)* | Decrease / Increase **Steering** speed by **5%** |
| **`[`** / **`]`** | Decrease / Increase **Weapon** preset by **10%** |
| **`q`** | Safely disarm, flush 6 safe neutral/OFF frames, and quit |

### Built-In Safety Layers
1. **Physical Hardware Override:** Flip **`SwD` UP** on your FS-i6 at any instant (<10 ms) to cut off the Pi Zero W and restore manual stick control.
2. **Crash-Safe DMA Watchdog:** `PigpioPPMBackend` transmits finite 2-frame bursts (`~40 ms`, strictly 1 playing + 1 queued) via `WAVE_MODE_ONE_SHOT_SYNC` instead of infinite repeat loops—if Python freezes or receives `SIGKILL`, PPM stops within ~40–80 ms.
3. **Clean Shutdown Flush:** Exiting teleop or a script synchronously transmits **6 complete safe frames (~120 ms)** of `CH1=1500, CH2=1500, CH3=1000` and waits for DMA completion before stopping PPM.
4. **Independent Weapon Interlock:** CH3 is hard-locked at **`1000 µs` (`-100%` OFF)** until both Drive (`1`) and Weapon (`2`) are explicitly armed, and cutting the weapon bypasses slew-rate limiting for instantaneous shutoff.
5. **Malenki-HV Built-In Failsafe:** If the RF link drops, the Malenki-HV automatically shuts off all drive and weapon outputs.

### Tuning Feel (`configs/combat_bot.toml`)
You can tune pulse durations, endpoints, direction inversion, and slew rates in [configs/combat_bot.toml](configs/combat_bot.toml):
* `throttle_deadman_s = 0.18` / `steering_deadman_s = 0.12` — per-tap pulse length in SSH teleop *(note: holding a key over SSH pauses briefly during macOS's ~450 ms initial key-repeat delay because SSH terminals don't send key-release events; tapping keys gives crisp micro-steps)*.
* `reverse = true` — flip any channel direction in software.
* `slew_us_per_s` — ramp rate for smooth spin-up (always bypassed on stop/disarm/E-stop).

---

## 7. Autonomous AI Driving (USB Camera + Local Skills + Gemini Live 1)

`pc-radio` uses a **3-layer hierarchical control stack** designed for reliable real-time autonomy on a **Raspberry Pi 3B (or 4)** running **64-bit Raspberry Pi OS Lite** with a solid **5.1 V / 2.5 A–3.5 A** power supply:

1. **Layer 1 — Exact 20 ms Frame-Counted PPM (`pigpio_ppm.py`):** Keeps `burst_frames = 2` (80 ms crash-safe DMA cutoff) while packing two individually stepped frames (`[frame_0, frame_1]`) per wave for exact 20 ms pulse resolution with zero ±40 ms quantization jitter.
2. **Layer 2 — Local Closed-Loop Motion Skills & Fast V4L2 Vision (`camera.py`, `vision_guard.py`, `motion_skills.py`):**
   - OpenCV V4L2 capture (`CAP_PROP_BUFFERSIZE = 1` + background `grab()` drain thread) with mean-normalized luma MAD visual settle gating (`~120–180 ms` provably stationary frames).
   - Vectorized NumPy/OpenCV `ArenaTracker` (`<5 ms` on Pi 3B) with isotropic 4:3 geometry, HSV marker tracking (single yellow front tape default or `--marker-color none` fallback), full-border scanning, and `CarpetKinematics`.
   - 6 task-agnostic local closed-loop skills hosted inside `pc-radio daemon`: `drive_to`, `follow_waypoints` (≤4 points, ≤8 s cap), `turn_to_heading`, `turn_by`, `move_relative`, and `stop_robot`.
3. **Layer 3 — Gemini Live 1 Visual Pilot (`live-drive`) or `agy` CLI:**
   - Client renders a **`640×480` Visual Grounding HUD** (`0.0–1.0` coordinate grid, `[0.12..0.88]` safe box, robot ring + heading arrow, active waypoints, keepout circles) at `1.0 FPS` so Gemini plans high-level spatial skills instead of guessing raw motor PWM.

### A. One-Time Setup on the Pi (OpenCV/NumPy via `apt` + Gemini SDK + API Key)

1. Install prebuilt ARM64 OpenCV/NumPy (`apt`, never `pip` on Pi 3B!) and the `google-genai` SDK:
   ```bash
   cd ~/pc-radio && git pull
   sudo apt-get update
   sudo apt-get install -y python3-opencv python3-numpy ffmpeg v4l-utils fswebcam
   source .venv/bin/activate
   pip install -e ".[pi,ai]"
   ```
   *(If your `.venv` was created without `--system-site-packages`, re-run `./scripts/setup_pi.sh` so `.venv` sees `python3-opencv` and `python3-numpy`.)*
2. Save your Gemini API key in a **local gitignored `.env` file** on the Pi *(never commit `.env`!)*:
   ```bash
   echo 'GEMINI_API_KEY=your_api_key_here' > ~/pc-radio/.env
   chmod 600 ~/pc-radio/.env
   ```

### B. Start the Safety Daemon (Terminal 1 — Always Required for Skills & Live AI)

Keep **`SwD` UP** on your FS-i6 while powering on the robot, start the daemon, then flip **`SwD` DOWN** when ready:
```bash
source ~/pc-radio/.venv/bin/activate
pc-radio daemon --arm-drive --max-move-s 1.5
```
* Confirm it prints **`Camera: WARM [opencv: 640x480 MJPG@30fps]`** (or YUYV fallback) and **`Throttled: 0x0`**.
* **Weapon safety:** CH3 weapon stays **hard-locked OFF (`1000 µs`)** unless you explicitly pass `--allow-weapon`.
* **Instant override:** Flip **`SwD` UP** on your FS-i6 (or press **`Ctrl-C`** in Terminal 1) at any moment.

### C. Optional 4-Point Bird's-Eye Perspective Warp (For Angled Tripod Cameras)

If your camera is mounted on an angled tripod (~45–60°) rather than straight overhead, a 1-minute 4-point floor homography turns the feed into a true 1:1 top-down map before both tracking and the HUD Gemini sees:

```bash
# 1) Save a raw frame with a crisp 0.1..0.9 coordinate grid to /tmp/warp_grid.jpg
pc-radio calibrate-warp
# Inspect from your Mac: scp <user>@battlebot.lan:/tmp/warp_grid.jpg /tmp/ && open /tmp/warp_grid.jpg

# 2) Read 4 corners of a rough square on the floor (Top-Left;Top-Right;Bottom-Right;Bottom-Left):
pc-radio calibrate-warp --corners "0.18,0.22;0.82,0.22;0.94,0.88;0.06,0.88"
# Inspect the warped top-down result: scp <user>@battlebot.lan:/tmp/warp_result.jpg /tmp/ && open /tmp/warp_result.jpg

# Disable anytime:
pc-radio calibrate-warp --clear
```
*(Saved automatically to `/tmp/battlebot_warp.json` and auto-loaded by `pc-radio daemon`, or persist permanently via `floor_corners` under `[camera]` in [configs/combat_bot.toml](configs/combat_bot.toml).)*

### D. Staged Bench-to-Floor Verification (Terminal 2)

Activate `.venv` in Terminal 2 (`source ~/pc-radio/.venv/bin/activate`) and verify lower layers before launching Gemini Live:

1. **Camera, Tracker & HUD Check (Robot OFF):**
   ```bash
   pc-radio camera-bench --seconds 5
   pc-radio track-check          # saves 640x480 HUD preview to /tmp/battlebot_hud.jpg
   # Inspect HUD from your Mac:
   # scp <user>@battlebot.lan:/tmp/battlebot_hud.jpg /tmp/ && open /tmp/battlebot_hud.jpg
   ```
   Check for `measured_fps >= 20`, `tracker_p95_ms < 10`, `dma_underruns == 0`, and `throttled == "0x0"`.
2. **4-Pulse Floor Calibration (Robot ON, `SwD` DOWN):**
   ```bash
   pc-radio calibrate
   ```
   Measures live CW/CCW turn rates and straight speed + returns to start using exact 20 ms pulses and visual settle gating.
3. **Standalone Local Motion Skills (No VLM):**
   ```bash
   pc-radio skill turn-to --deg 0
   pc-radio skill drive-to --x 0.72 --y 0.65
   pc-radio skill waypoints --points "0.75,0.65;0.75,0.28;0.30,0.28;0.30,0.65" --keepout 0.55,0.45,0.14
   # Gemini-seeded / markerless zero-tape test:
   pc-radio skill locate --x 0.50 --y 0.70 --heading 0
   pc-radio skill --marker-color none turn-by --deg 90
   pc-radio skill --marker-color none move-rel --distance -0.15
   ```

### E. Launch Gemini Live 1 Pilot (`pc-radio live-drive`) + Optional Audience HUD & Voice

Streams the `640×480` Visual Grounding HUD at `1.0 FPS` over WebSocket to **`gemini-live-1`** (`v1beta`). By default it runs **`--thinking medium`** (`NON_BLOCKING` motion skills with background reasoning, anti-hijack keepout masking, Gemini-seeded `locate_robot` support, automatic lost-visuals backtracking, and `proactive_video=False`):

```bash
pc-radio live-drive \
  --hud-server \
  --goal "Drive the black robot in a smooth 360-degree circle around the blue hexapod without colliding or leaving the frame."
```
* **Live Audience Dashboard (`--hud-server`):** Open **`http://battlebot.lan:8080`** in any browser on your LAN to watch the live `640×480` HUD stream, Gemini's live spoken transcripts, active skill log, and send live operator redirects or trigger **E-STOP** from the browser!
* **Live Gemini Voice Commentary (`--audio-out`):** Streams Gemini's native 24 kHz voice out the Pi speaker (via `aplay`/`paplay`/`play`) with instant barge-in cut on operator redirect.
* **Zero-Tape / Any-Robot Mode:** Pass `--marker-color none` — Gemini can point to the robot with `locate_robot(x, y, heading_deg)` and the Pi fuses motion-delta tracking automatically.
* **Workshop Teaching Comparison (`--pure-gemini`):** Exposes *only* `turn_by` + `move_relative` (zero closed-loop local waypoints) to demonstrate Pure VLM vs. Hybrid System 2 + System 1 robotics side by side.
* *(All flags: `--thinking minimal|low|medium|high`, `--fps 1.0`, `--max-seconds 0`, `--marker-color yellow|orange|green|magenta|cyan|none`, `--hud-server`, `--hud-port 8080`, `--audio-out`, `--pure-gemini`, `--no-calibrate`, `--no-hud`.)*

### F. Interactive Agentic CLI (`agy`)

Launch `agy` in `~/pc-radio` and point it at [AGENT_DRIVER.md](AGENT_DRIVER.md). It can call any of the closed-loop `pc-radio skill ...` commands (or `pc-radio snap` / `track-check` / `move`) directly against the running daemon.

---

## 8. Python API (Custom Autonomy Scripts)

When writing your own vision/control loop in Python, import `CombatRobotController` directly for jitter-free 50 Hz control:

```python
import time
from pc_radio import CombatRobotController

with CombatRobotController(backend="pigpio") as bot:
    bot.enable_drive_deadman(True)   # auto-zeros drive if your loop stalls
    bot.arm_drive()

    # Example vision/AI control loop
    bot.set_drive(throttle=0.8, steering=-0.3)
    time.sleep(0.1)

    # Weapon requires explicit arming (CH3 stays locked at 1000 us otherwise)
    bot.arm_weapon()
    bot.set_weapon(0.5)              # 50% weapon -> 1500 us
    time.sleep(0.3)
    bot.set_weapon(0.0)              # -100% weapon -> 1000 us OFF instantaneously
    bot.disarm()
```
