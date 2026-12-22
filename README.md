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

## 7. Autonomous AI Driving (USB Camera + Gemini)

`pc-radio` includes a warm camera stream (`~50 ms` per `320×240` JPEG via `ffmpeg`) and a local safety daemon (`pc-radio daemon`) that supports **three AI driving modes**. For AI + webcam workloads, use a **Raspberry Pi 3B (or 4)** running **64-bit Raspberry Pi OS Lite** with a solid **5.1 V / 2.5 A–3.5 A** power supply (to avoid USB-camera brownouts).

### Comparing the 3 AI Driving Modes

| Mode | Command | How It Works | Best For |
| :--- | :--- | :--- | :--- |
| **Tier 1 (`agy` CLI)** | `agy` + `pc-radio move`/`sequence` | Agent runs CLI commands turn-by-turn and inspects `/tmp/battlebot_view.jpg` | Interactive experimentation & multi-step reasoning (`~3–8 s/step`) |
| **Tier 2 (`ai-drive`)** | `pc-radio ai-drive` | Direct stateless Python loop using the **Gemini Interactions API** (`gemini-helium`, `thinking_level="minimal"`) with strict JSON output (`throttle`, `steering`, `duration_s`) and pipelined continuous driving | **Most predictable & debuggable fast driving** (`~0.6–1.2 s/step`, no conversation drift, easy `--step-mode`) |
| **Tier 3 (`live-drive`)** | `pc-radio live-drive` | Persistent WebSocket to **Gemini Live 1** (`gemini-live-1`, `v1beta`) streaming continuous `1.5 fps` video with `NON_BLOCKING` `set_drive` tool calls | **Smoothest real-time continuous motion & live mid-run steering** (sees motion continuously across frames; type nudges like `tighter` or `stop` in SSH while it drives) |

### A. One-Time Setup on the Pi (Camera + Gemini SDK + API Key)

1. Install system video tools and the `google-genai` SDK:
   ```bash
   cd ~/pc-radio && git pull
   sudo apt-get install -y ffmpeg v4l-utils fswebcam
   source .venv/bin/activate
   pip install -e ".[pi,ai]"
   ```
2. Save your Gemini API key in a **local gitignored `.env` file** on the Pi *(never commit `.env`!)*:
   ```bash
   echo 'GEMINI_API_KEY=your_api_key_here' > ~/pc-radio/.env
   chmod 600 ~/pc-radio/.env
   ```
3. *(Optional)* Verify camera framing & exposure (`brightness = 80`, `gain = 20`, `YUYV` are pre-configured in [configs/combat_bot.toml](configs/combat_bot.toml)):
   ```bash
   pc-radio snap /tmp/battlebot_view.jpg
   # On your Mac:
   scp <user>@battlebot.lan:/tmp/battlebot_view.jpg /tmp/battlebot_view.jpg && open /tmp/battlebot_view.jpg
   ```

### B. Start the Safety Daemon (Terminal 1 — Always Required for AI Modes)

Keep **`SwD` UP** on your FS-i6 while powering on the robot, start the daemon, then flip **`SwD` DOWN** when ready for AI control:
```bash
source ~/pc-radio/.venv/bin/activate
pc-radio daemon --arm-drive --max-move-s 1.5
```
* Confirm it prints **`Camera: WARM (320x240@15fps)`**.
* **Weapon safety:** CH3 weapon stays **hard-locked OFF (`1000 µs`)** unless you explicitly pass `--allow-weapon`.
* **Instant override:** Flip **`SwD` UP** on your FS-i6 (or press **`Ctrl-C`** in Terminal 1) at any moment.

### C. Verify Camera Tracking & Launch an AI Pilot (Terminal 2)

Activate `.venv` in a second SSH terminal (`source ~/pc-radio/.venv/bin/activate`).

*(Recommended)* Place a strip of **bright yellow tape** across the robot's front wedge and run a 1-second check to confirm the local error-correction tracker locks onto your robot's position, heading, and the blue obstacle (and optionally test the 3-pulse floor/battery calibration standalone):
```bash
pc-radio track-check
pc-radio calibrate   # optional standalone 3-pulse CW/CCW/straight speed check
```

Both `ai-drive` and `live-drive` automatically run a **3-pulse startup self-calibration** (skip with `--no-calibrate`) plus the **closed-loop visual guardrail** (`--marker-color yellow`, disable with `--no-guard`) that:
* Measures real **CW deg/s**, **CCW deg/s**, **straight travel speed**, and **straight-line pull** on your current carpet & battery, injects the measured durations directly into Gemini, and auto-tunes `max_turn_s`, `max_hold_s`, and `steering_trim`.
* Clamps single-move duration (`0.28 s` forward / `0.18 s` spot-turn before auto-tuning) while keeping **firm carpet breakaway torque** (`0.85` throttle / `0.90` steering) so turns never stall on carpet and never whip off-camera.
* Detects **overspun turns / jumps** (`OVERSHOT_TURN` / `OVERSHOT_DISTANCE` → auto-shortens pulse duration instead of starving torque), **straight-line veer/drift** (`VEER_DRIFT` → learns bounded auto steering trim), **carpet stalls** (`STALLED`), and **wrong turn sign**.
* Enforces a **frame-edge geofence** (`EDGE_GUARD`) and **obstacle avoidance** (`OBSTACLE_GUARD`) that automatically stops, reverses, or turns back toward the center—and halts immediately if the robot leaves camera view (`TARGET_LOST`).

#### Tier 2 — Fast Closed-Loop Direct API (`ai-drive`, recommended first!)
Sends one fresh `320×240` frame + exact ground-truth `(x, y, heading)` telemetry per step to **`gemini-helium`** (`thinking_level="minimal"`), stops crisply between moves to measure actual motion deltas, and auto-corrects errors:
```bash
pc-radio ai-drive \
  --model gemini-helium \
  --thinking minimal \
  --goal "Drive the black robot (bright yellow tape marks its FRONT) in a smooth 360-degree circle around the blue hexapod without hitting it or leaving the frame."
```
*(Add `--continuous` for bounded pipelined motion; tune caps with `--max-throttle`, `--max-steering`, `--max-hold-s`.)*

#### Tier 3 — Real-Time Streaming Video (`gemini-live-1`)
Streams live `1.5 fps` video over WebSocket to **Gemini Live 1** (`gemini-live-1`) with the same live guardrail monitoring every frame and tool call. While running, you can type live text instructions + `Enter` right in SSH (e.g. `tighter circle`, `reverse`, or `stop`):
```bash
pc-radio live-drive \
  --goal "Drive the black robot (bright yellow tape marks its FRONT) in a smooth continuous 360-degree circle around the blue hexapod without colliding or leaving the frame."
```
*(Useful flags: `--model gemini-live-1`, `--fps 1.5`, `--max-seconds 90`, `--max-hold-s 0.55`, `--max-steering 0.50`, `--thinking minimal|low|medium|high`.)*

#### Tier 1 — Interactive Agentic CLI (`agy`)
Launch `agy` in `~/pc-radio` and point it at [AGENT_DRIVER.md](AGENT_DRIVER.md). It can call `pc-radio snap`, `pc-radio move --throttle ... --steering ... --seconds ... --snap`, and `pc-radio sequence --moves '[...]' --snap` using the daemon's ~50 ms warm camera.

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
