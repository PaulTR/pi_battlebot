# AI Battlebot Driver Guide (`agy` + Gemini 4 Neon)

This guide gives the **Antigravity CLI (`agy`)** safe, closed-loop visual driving control of the battlebot through the `pc-radio` safety daemon and USB webcam (`/dev/video0`).

---

## 1. Launch Setup (Two SSH Terminals on the Pi 3B)

### Terminal 1 — Start the Safety Daemon (Human Operator)
Make sure the FS-i6 is bound, **`SwD` is UP** (manual safe) while starting, then flip **`SwD` DOWN** when ready for AI driving:

```bash
source ~/pc-radio/.venv/bin/activate
pc-radio daemon --arm-drive --max-move-s 1.0
```
* **Weapon safety:** By default, CH3 weapon is **hard-locked OFF (`1000 µs`)** inside the daemon—the AI cannot spin the weapon unless you explicitly pass `--allow-weapon`.
* **Instant override:** Flip **`SwD` UP** on your FS-i6 (or press **`Ctrl-C`** in Terminal 1) at any moment to cut AI control immediately.

### Terminal 2 — Launch `agy` with Gemini 4 Neon
```bash
cd ~/pc-radio
source .venv/bin/activate
agy
```
*(Tip: Inside `agy`, use `/model` to select **Gemini 4 Neon (Low)** for faster visual driving cycles—or **Gemini 4 Hydrogen** for even lower latency.)*

---

## 2. Copy-Paste Starter Prompt for `agy`

Paste this into `agy` to let Gemini 4 Neon calibrate itself and drive around the room safely:

> Read `AGENT_DRIVER.md` and drive the battlebot using `./.venv/bin/pc-radio`.
> Your goal: explore the open carpet area cleanly for 8 steps without hitting chair legs, walls, books, or the camera.
> First run `pc-radio status` and `pc-radio snap /tmp/battlebot_view.jpg`, inspect the image, do a tiny 0.20s calibration nudge forward so you see the robot's exact position and heading in frame, then navigate safely using short 0.15s–0.40s bursts with `--snap`. Always run `pc-radio stop` when finished or if you ever lose sight of the robot.

---

## 3. Agent Tool Reference (Read by `agy`)

All commands talk to the running `pc-radio daemon` (which continuously holds 50 Hz neutral PPM between bursts and enforces hard safety limits).

### Inspect Status
```bash
pc-radio status
```

### Capture a Fresh Camera Frame
```bash
pc-radio snap /tmp/battlebot_view.jpg
```
Then **inspect `/tmp/battlebot_view.jpg`** using your file/image reading tool before deciding the next action.

### Execute One Bounded Move (+ Immediate Follow-Up Snapshot)
```bash
pc-radio move --throttle <T> --steering <S> --seconds <D> --snap /tmp/battlebot_view.jpg
```
* `--throttle`: **`+1.0`** = full forward, **`-1.0`** = full reverse, **`0.0`** = none (note: carpet friction usually needs `0.6–1.0`).
* `--steering`: **`+1.0`** = turn right, **`-1.0`** = turn left, **`0.0`** = straight (skid-steering on carpet usually needs `0.75–1.0` for crisp turns).
* `--seconds`: Burst duration in seconds. **Use short bursts (`0.15`–`0.40` s)** for nimble, controllable steps. The daemon automatically returns drive to neutral and pauses briefly to settle before taking the `--snap` photo.
* After every `move --snap`, **read `/tmp/battlebot_view.jpg` again** to verify what actually moved before issuing the next command!

### Emergency Stop / Disarm
```bash
pc-radio stop
```
Immediately latches `ESTOP` (CH1=`1500 µs`, CH2=`1500 µs`, CH3=`1000 µs` OFF).

---

## 4. Visual Driving Rules for the AI Agent

1. **Always Look First, Move Second:** Never issue blind multi-step sequences—snap, inspect, execute ONE bounded burst with `--snap`, and re-inspect.
2. **Self-Calibrate on Turn 1:** Compare the baseline photo against a small **`--throttle 0.85 --steering 0.0 --seconds 0.20`** nudge to learn:
   - Where the robot is in the frame (if using a stationary camera),
   - Which direction corresponds to forward vs. left/right from the camera's viewpoint, and
   - How far a 0.20 s burst moves across the carpet.
3. **Stay Safe & In Frame:** Keep clear of furniture legs, cords, walls, and the camera itself. If the robot gets close to an obstacle or edge of frame, reverse or turn away in short 0.15–0.25 s bursts.
4. **Never Touch the Weapon:** Do not call `pc-radio weapon` unless explicitly instructed by the human operator.
5. **Clean Finish:** Always end your run with `pc-radio disarm` (or `pc-radio stop`) and summarize what you saw and where the robot ended up.
