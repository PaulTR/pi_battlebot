---
description: Core engineering, hardware safety, vision, and Gemini Live API rules for the pc-radio autonomous battlebot repository.
---

# `pc-radio` Project Rules & Learned Invariants

Follow these bench-verified rules whenever modifying, testing, or extending `pc-radio`.

## 1. Architecture, Generality & Teaching Focus
- **Stay 100% obstacle-, robot-, and task-agnostic:** Never hardcode specific obstacle colors, object names, or task geometry (e.g., `"blue"`, `"hexapod"`, `"orbit"`) into `src/`. Gemini visually identifies obstacles and passes dynamic `keepout_circles` / `locate_robot` seeds; all skills and prompts must generalize to arbitrary obstacles and natural-language goals.
- **Keep it Gemini-driven and teachable:** Follow the **System 2 (Gemini Live) + System 1 (Pi local closed-loop reflexes)** pattern so the codebase stays clean for workshops and tutorials (supporting hybrid skills, `--marker-color none` zero-tape mode, `--pure-gemini` comparison mode, optional `--hud-server`, and optional `--audio-out`).
- **Scope discipline:** Tier 2 (`ai-drive`) is intentionally retired; keep autonomous driving focused on `live-drive` (`gemini-live-1`), `pc-radio skill`, and `agy`.
- **Multi-bot readiness:** Future bot-vs-bot setups run **each robot on its own independent Pi + FS-i6 transmitter + USB camera** using this same repo. Do not assume shared cross-Pi coordinates or LAN camera sharing unless explicitly requested.

## 2. Public-Repo Hygiene & Safety Interlocks
- **Zero secrets or personal identifiers:** This is a public repository. Never commit or hardcode API keys (`GEMINI_API_KEY`, `AQ.*`, `AIza*`), personal usernames, local machine paths, or private LAN IPs. Store keys only in gitignored `.env` (`chmod 600`). Never auto-commit or `git push` unless explicitly asked.
- **Weapon safety (CH3):** `safe_us = 1000` (`-100%` OFF). `daemon.py` MUST keep CH3 hard-locked OFF unless `--allow-weapon` is explicitly passed at startup. Disarm and E-stop must always bypass slew-rate limiting.
- **Non-blocking preemption:** `cancel_skill`, `stop`, `disarm`, `status`, `snap`, `observe`, `seed_robot`, and `locate_robot` in `daemon.py` must NEVER acquire `_action_lock`.

## 3. Hardware & Raspberry Pi 3B Constraints (Bench-Verified)
- **FlySky FS-i6 Trainer PPM:** 6 channels, **negative polarity** (`positive_polarity = false`, idle HIGH 3.3 V, `400 µs` LOW separator pulses), `20,000 µs` exact frame, BCM GPIO 18 via `360 Ω` series resistor (`BLACK` = `PPM_IN`, outer shield = `GND` < 2 Ω). FS-i6 `Throttle hold` MUST be OFF when `SwD` is Trainer switch (otherwise CH3 stays locked at `-100%`).
- **Exact 20 ms PPM without dropping the crash cutoff:** Keep `burst_frames = 2` (~40–80 ms crash-safe DMA cutoff via `WAVE_MODE_ONE_SHOT_SYNC`), and pack two individually stepped frames (`[frame_0, frame_1]`) per wave using `SafetyController.start_pulse(n_frames)` + `backend.ready_for_burst()`. Never drop `burst_frames` to `1` and never drop ticks silently.
- **Pi 3B (904 MB RAM, 64-bit Debian Trixie) packaging & power:**
  - Install `python3-opencv` and `python3-numpy` **exclusively via `apt-get`** (never via `pip` on Pi 3B), and keep `.venv` created with `--system-site-packages`.
  - On Debian Trixie, `pigpio` has no `apt` candidate; `scripts/setup_pi.sh` builds it from source.
  - USB camera + Wi-Fi + AI requires a solid **5.1 V / 3.0–3.5 A** supply (`vcgencmd get_throttled` must be `0x0`).
- **GIL & CPU isolation:** Render the `640×480` HUD, JPEG/base64, WebSocket TLS, web dashboard, and audio output strictly in the **client process** (`live_driver.py`), never inside `daemon.py`. Run `ArenaTracker` on demand only (never as a continuous 30 Hz idle loop).
- **Cross-platform dev tests:** Local dev machines may lack `cv2`, `numpy`, and `PIL`. Every vision, warp, HUD, and audio module MUST preserve clean pure-Python fallbacks so `.venv/bin/pytest -v` passes offline everywhere while running vectorized OpenCV/NumPy on the Pi.

## 4. Vision, Perspective & Carpet Kinematics Invariants
- **Low-latency capture & settle:** Use OpenCV V4L2 (`CAP_PROP_BUFFERSIZE = 1` + background `grab()` drain thread). Validate `median_luma > 10` before accepting `MJPG` (fallback to `YUYV` to guard against broken MJPG sensors). Apply `v4l2-ctl` controls individually so one unsupported control never aborts the rest (`brightness=80, gain=20, backlight_compensation=1, power_line_frequency=2`). Gate every post-pulse observation with `wait_until_settled()` (mean-normalized luma MAD + timestamp barrier)—never use blind sleeps or stale `wait_fresh=False` reads during calibration or skills.
- **Geometry & angled cameras:** Keep normalized `(x, y) ∈ [0..1]` at the HUD/VLM boundary, but perform all internal angles (`atan2(dy * aspect, dx)`), distances, speeds, and keepouts in isotropic frame-width units. Support optional 4-point bird's-eye homography (`warp.py` / `calibrate-warp`) with neutral grey `(90, 90, 90)` borders so warped margins never look like a dark robot.
- **Anti-hijack tracking:** Always mask Gemini's active `keepout_circles` (`radius * 0.92`) from dark-blob fallback and stray highlights, enforce temporal continuity (`MAX_FALLBACK_JUMP_ISO = 0.32`), scan full frame edges (no 2-px crop), and fuse `observe_motion_delta()` when static tracking misses in zero-tape runs.
- **Carpet stiction physics:** Weak spot-turns (`±0.45–0.55`) stall on carpet, and heavy mixed `throttle + steering` stalls the inner wheel and whips wildly. Use firm breakaway torque (`~0.80–0.85`) with exact 20 ms frame-counted pulses (`t_d ≈ 0.06 s`), bound rolling steering trim to `|ste| <= 0.20`, check safe bounds `[0.07, 0.93]` and keepouts *before* stall auto-backoff, and gate online `CarpetKinematics` EMA updates strictly on unclipped `front_marker` deltas (`|Δθ| >= 12°` or `Δs >= 0.03`).

## 5. Gemini Live API (`gemini-live-1`, `v1beta`) Protocol Rules
- Always connect via `genai.Client(..., http_options={"api_version": "v1beta"})` with `response_modalities=["AUDIO"]`. Either play 24 kHz PCM chunks via `LiveAudioPlayer` (`--audio-out`, flushing on `interrupted=True`) or drain/discard them without buffering in RAM.
- **Thinking-level protocol matrix:**
  - `thinking_level="medium"` (default), `"low"`, or `"high"` (background reasoning): ALL tools MUST declare `behavior="NON_BLOCKING"`, MUST OMIT `FunctionResponse.scheduling`, monitor `server_content.interaction_status`, and apply the anti-thrash busy guard.
  - `thinking_level="minimal"`: supports `BLOCKING` motion skills + `NON_BLOCKING` `stop_robot`/`locate_robot` + top-level `types.FunctionResponse(..., scheduling="SILENT")` on operator preemption (NEVER place `"scheduling"` inside the `response` dict!).
- Set `proactivity=types.ProactivityConfig(proactive_video=False)` (never `proactive_audio=False`), `media_resolution=MEDIA_RESOLUTION_MEDIUM`, `turn_coverage="TURN_INCLUDES_ALL_INPUT"`, `ContextWindowCompressionConfig`, and `SessionResumptionConfig` (reconnect cleanly on `GoAway`).
- Stream the `640×480` HUD at `1.0 FPS` with **zero periodic text telemetry spam**. Serialize all `session.send_*` calls under a single `ws_send_lock`, honor `msg.tool_call_cancellation` without sending duplicate responses, push 1 fresh settled HUD frame right before every `FunctionResponse`, and instruct Gemini to backtrack via `move_relative` whenever visuals on the robot are lost (`BOT:LOST` / `target_lost`).

## 6. Required Verification Before Handoff
Run `.venv/bin/pytest -v`, verify affected `pc-radio ... --help` subcommands, and check tracked files for accidental secrets or personal identifiers before finishing any code change.
