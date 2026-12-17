"""SSH-friendly curses terminal teleop with independent throttle/steering caps and E-STOP."""

from __future__ import annotations

import curses
import time

from pc_radio.core.safety import SafetyInterlockError
from pc_radio.core.types import SafetyState
from pc_radio.frontends.api import CombatRobotController


def _render_bar(us: int, width: int = 24) -> str:
    frac = max(0.0, min(1.0, (us - 1000) / 1000.0))
    pos = int(round(frac * (width - 1)))
    chars = ["-"] * width
    chars[width // 2] = "|"
    chars[pos] = "#"
    return "[" + "".join(chars) + "]"


def run_ssh_teleop(controller: CombatRobotController) -> None:
    """Launch interactive terminal teleop suitable for SSH sessions on Raspberry Pi Zero W."""
    controller.enable_drive_deadman(True)

    def _curses_main(stdscr: curses.window) -> None:
        curses.curs_set(0)
        stdscr.nodelay(True)
        stdscr.keypad(True)

        # Independent speed settings (scaled further by safety.max_*_scale in combat_bot.toml)
        throttle_power = 1.0
        steering_power = 0.85
        weapon_preset = 1.0
        status_msg = "Booted DISARMED (CH3=1000us OFF). Flip FS-i6 Trainer SW when ready."

        while True:
            # Drain all pending keys each tick so macOS key-repeat never queues up lag!
            keys: list[int] = []
            while True:
                k = stdscr.getch()
                if k == -1:
                    break
                keys.append(k)

            quit_requested = False
            for key in keys:
                if key in (ord(" "), 27):  # SPACE or ESC -> instant E-STOP
                    controller.estop()
                    status_msg = "!!! E-STOP LATCHED (CH3=1000us OFF) — Press 'r' to reset !!!"
                    break
                if key in (ord("q"), ord("Q")):
                    controller.disarm()
                    quit_requested = True
                    break
                if key in (ord("r"), ord("R")):
                    controller.reset_estop()
                    status_msg = "E-STOP cleared -> DISARMED."
                elif key == ord("0"):
                    controller.disarm()
                    status_msg = "DISARMED (drive neutral, weapon OFF)."
                elif key == ord("1"):
                    try:
                        controller.arm_drive()
                        status_msg = "DRIVE ARMED (weapon still DISARMED)."
                    except SafetyInterlockError as exc:
                        status_msg = f"Arm blocked: {exc}"
                elif key == ord("2"):
                    try:
                        controller.arm_weapon()
                        status_msg = "WEAPON ARMED! Press 'o' to spin ON, 'p'/SPACE to stop."
                    except SafetyInterlockError as exc:
                        status_msg = f"Weapon arm blocked: {exc}"
                elif key == ord("3"):
                    controller.disarm_weapon()
                    status_msg = "Weapon DISARMED (CH3=1000us OFF)."
                elif key in (ord("o"), ord("O")):
                    if controller.weapon_armed:
                        controller.set_weapon(weapon_preset)
                        status_msg = f"WEAPON ON ({int(weapon_preset * 100)}%)."
                    else:
                        status_msg = "Weapon is DISARMED — press '2' to arm weapon first."
                elif key in (ord("p"), ord("P"), ord("k"), ord("K")):
                    controller.set_weapon(0.0)
                    status_msg = "Weapon OFF (CH3=1000us)."
                elif key == ord("["):
                    weapon_preset = max(0.1, round(weapon_preset - 0.1, 2))
                    if controller.weapon_armed and controller.safety.get_targets()[2] > 0:
                        controller.set_weapon(weapon_preset)
                    status_msg = f"Weapon preset: {int(weapon_preset * 100)}%"
                elif key == ord("]"):
                    weapon_preset = min(1.0, round(weapon_preset + 0.1, 2))
                    if controller.weapon_armed and controller.safety.get_targets()[2] > 0:
                        controller.set_weapon(weapon_preset)
                    status_msg = f"Weapon preset: {int(weapon_preset * 100)}%"
                elif key in (ord("+"), ord("=")):
                    throttle_power = min(1.0, round(throttle_power + 0.05, 2))
                    status_msg = f"Throttle speed: {int(round(throttle_power * 100))}%"
                elif key in (ord("-"), ord("_")):
                    throttle_power = max(0.05, round(throttle_power - 0.05, 2))
                    status_msg = f"Throttle speed: {int(round(throttle_power * 100))}%"
                elif key in (ord("."), ord(">")):
                    steering_power = min(1.0, round(steering_power + 0.05, 2))
                    status_msg = f"Steering speed: {int(round(steering_power * 100))}%"
                elif key in (ord(","), ord("<")):
                    steering_power = max(0.05, round(steering_power - 0.05, 2))
                    status_msg = f"Steering speed: {int(round(steering_power * 100))}%"
                elif key in (ord("w"), ord("W"), curses.KEY_UP):
                    controller.set_throttle(throttle_power)
                elif key in (ord("s"), ord("S"), curses.KEY_DOWN):
                    controller.set_throttle(-throttle_power)
                elif key in (ord("a"), ord("A"), curses.KEY_LEFT):
                    controller.set_steering(-steering_power)
                elif key in (ord("d"), ord("D"), curses.KEY_RIGHT):
                    controller.set_steering(steering_power)
                elif key in (ord("x"), ord("X")):
                    controller.set_drive(throttle=0.0, steering=0.0)

            if quit_requested:
                break

            frame = controller.last_frame
            stdscr.erase()
            row = 0
            stdscr.addstr(row, 0, f"=== pc-radio SSH Teleop ({controller.config.name}) ==="); row += 1
            state = controller.state
            w_label = "ARMED" if controller.weapon_armed else "SAFE/OFF"
            eff_thr = int(round(throttle_power * controller.config.safety.max_throttle_scale * 100))
            eff_str = int(round(steering_power * controller.config.safety.max_steering_scale * 100))
            eff_wpn = int(round(weapon_preset * controller.config.safety.max_weapon_scale * 100))
            stdscr.addstr(
                row,
                0,
                f"State: {state.value:<9} | Weapon: {w_label:<8} | "
                f"Thr: {eff_thr:3d}% | Steer: {eff_str:3d}% | Wpn: {eff_wpn:3d}%",
            ); row += 1
            stdscr.addstr(row, 0, f"Status: {status_msg}"); row += 2

            if frame is not None:
                labels = ["CH1 Steer ", "CH2 Drive ", "CH3 Weapon", "CH4 Aux4  ", "CH5 Aux5  ", "CH6 Aux6  "]
                for idx, us in enumerate(frame.channels_us):
                    lbl = labels[idx] if idx < len(labels) else f"CH{idx + 1}       "
                    pct = int(round((us - 1500) / 5.0))
                    stdscr.addstr(
                        row,
                        0,
                        f"  {lbl}: {us:4d} us ({pct:+4d}%)  {_render_bar(us)}",
                    )
                    row += 1
                row += 1
                stdscr.addstr(row, 0, f"TX Frame Seq: {frame.seq}"); row += 2

            stdscr.addstr(row, 0, "Controls:"); row += 1
            stdscr.addstr(row, 0, "  SPACE / ESC : INSTANT E-STOP (latched)    r : Reset E-STOP"); row += 1
            stdscr.addstr(row, 0, "  1 / 0       : Arm Drive / Disarm All      q : Disarm & Quit"); row += 1
            stdscr.addstr(row, 0, "  2 / 3       : Arm Weapon / Disarm Weapon"); row += 1
            stdscr.addstr(row, 0, "  o / p       : Weapon ON / Weapon OFF      [ / ] : Weapon -/+10%"); row += 1
            stdscr.addstr(row, 0, "  WASD/Arrows : Drive   x : Instant Stop    - / + : Throttle -/+5%"); row += 1
            stdscr.addstr(row, 0, "                                            , / . : Steering -/+5%"); row += 1
            if state == SafetyState.ESTOP:
                row += 1
                stdscr.addstr(row, 0, ">>> E-STOP ACTIVE: ALL CHANNELS LOCKED TO SAFE NEUTRAL / WEAPON OFF <<<")

            stdscr.refresh()
            time.sleep(0.03)

    curses.wrapper(_curses_main)
