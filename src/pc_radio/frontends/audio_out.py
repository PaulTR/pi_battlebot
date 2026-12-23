"""Non-blocking Gemini Live 24 kHz PCM voice commentary player (`LiveAudioPlayer`).

Streams raw 24 kHz, 16-bit signed little-endian mono PCM chunks
(`audio/pcm;rate=24000`) to a local CLI audio player (`aplay`, `paplay`, or SoX
`play`) using a dedicated background writer thread and bounded queue so the
Gemini Live WebSocket receive loop never blocks on audio I/O.

Supports instant barge-in interruption (`interrupt()`), flushing queued PCM
chunks and restarting the player pipe so stale speech cuts off immediately.

Zero external pip dependencies; degrades cleanly to a no-op when disabled or
when no CLI player binary is installed.
"""

from __future__ import annotations

import contextlib
import queue
import shutil
import subprocess
import threading
from pathlib import Path

DEFAULT_SAMPLE_RATE = 24000
DEFAULT_QUEUE_MAXSIZE = 64


def detect_audio_player_cmd(sample_rate: int = DEFAULT_SAMPLE_RATE) -> tuple[str, list[str]] | None:
    """Auto-detect an installed raw S16_LE mono PCM CLI player.

    Search order:
      1. `aplay`  (standard Raspberry Pi ALSA)
      2. `paplay` (PulseAudio / PipeWire)
      3. `play`   (SoX)
    """
    rate = str(int(sample_rate))
    candidates: list[tuple[str, list[str]]] = [
        ("aplay", ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-r", rate, "-c", "1"]),
        ("paplay", ["paplay", "--raw", "--format=s16le", f"--rate={rate}", "--channels=1"]),
        (
            "play",
            ["play", "-q", "-t", "raw", "-e", "signed-integer", "-b", "16", "-r", rate, "-c", "1", "-"],
        ),
    ]
    for name, cmd in candidates:
        if shutil.which(name) is not None:
            return name, cmd
    return None


class LiveAudioPlayer:
    """Background 24 kHz S16_LE mono PCM player with instant barge-in flush."""

    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        enabled: bool = True,
        player_cmd: list[str] | None = None,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")

        self._sample_rate = int(sample_rate)
        self._enabled = bool(enabled)
        self._cmd: list[str] | None = None
        self._backend_name = "none"
        self._available = False

        if not self._enabled:
            self._backend_name = "disabled"
        elif player_cmd is not None:
            if len(player_cmd) > 0:
                self._cmd = [str(part) for part in player_cmd]
                self._backend_name = Path(self._cmd[0]).name or self._cmd[0]
                self._available = True
        else:
            detected = detect_audio_player_cmd(self._sample_rate)
            if detected is not None:
                self._backend_name, self._cmd = detected
                self._available = True

        self._queue: queue.Queue[tuple[int, bytes]] = queue.Queue(
            maxsize=DEFAULT_QUEUE_MAXSIZE
        )
        self._queue_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._proc_lock = threading.Lock()

        self._generation = 0
        self._bytes_played = 0
        self._interrupts = 0
        self._dropped_chunks = 0

        self._proc: subprocess.Popen[bytes] | None = None
        self._stale_procs: list[subprocess.Popen[bytes]] = []
        self._restart_requested = threading.Event()
        self._stop_event = threading.Event()
        self._running = False
        self._writer_thread: threading.Thread | None = None

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def available(self) -> bool:
        return self._available

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def bytes_played(self) -> int:
        with self._state_lock:
            return self._bytes_played

    @property
    def interrupts(self) -> int:
        with self._state_lock:
            return self._interrupts

    @property
    def dropped_chunks(self) -> int:
        with self._state_lock:
            return self._dropped_chunks

    @property
    def is_active(self) -> bool:
        with self._state_lock:
            thread = self._writer_thread
            return (
                self._running
                and not self._stop_event.is_set()
                and thread is not None
                and thread.is_alive()
            )

    def __enter__(self) -> LiveAudioPlayer:
        self.start()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.stop()

    def start(self) -> bool:
        """Launch the audio backend subprocess and writer thread.

        Returns True if the audio backend launched, False if disabled or unavailable.
        """
        with self._state_lock:
            if self._running:
                return True
            if not self._enabled or not self._available or not self._cmd:
                return False

            proc = self._spawn_process()
            if proc is None:
                self._available = False
                return False

            self._stop_event.clear()
            self._restart_requested.clear()
            with self._proc_lock:
                self._proc = proc
            self._running = True
            thread = threading.Thread(
                target=self._writer_loop,
                name="live-audio-out",
                daemon=True,
            )
            self._writer_thread = thread
            thread.start()
            return True

    def enqueue(self, pcm_bytes: bytes) -> None:
        """Queue a raw PCM chunk without blocking; drops oldest chunk if full."""
        if not pcm_bytes:
            return
        with self._state_lock:
            if not self._running or self._stop_event.is_set():
                return
        data = bytes(pcm_bytes)
        with self._queue_lock:
            gen = self._generation
            while True:
                try:
                    self._queue.put_nowait((gen, data))
                    return
                except queue.Full:
                    try:
                        self._queue.get_nowait()
                        with self._state_lock:
                            self._dropped_chunks += 1
                    except queue.Empty:
                        pass

    def interrupt(self) -> None:
        """Drain queued PCM chunks and restart the player pipe immediately on barge-in."""
        with self._state_lock:
            if not self._running or self._stop_event.is_set():
                return
            self._interrupts += 1

        with self._queue_lock:
            self._generation += 1
            self._drain_queue_locked()

        # Terminate the active subprocess immediately so buffered playback stops now;
        # the writer thread owns closing stdin and spawning the replacement pipe.
        with self._proc_lock:
            old_proc = self._proc
            self._proc = None
            if old_proc is not None:
                self._stale_procs.append(old_proc)

        if old_proc is not None:
            with contextlib.suppress(OSError):
                old_proc.terminate()

        self._restart_requested.set()

    def stop(self) -> None:
        """Cleanly terminate the player subprocess and join the background thread."""
        with self._state_lock:
            thread = self._writer_thread
            was_running = self._running
            self._running = False
            self._writer_thread = None

        self._stop_event.set()
        self._restart_requested.clear()

        with self._queue_lock:
            self._generation += 1
            self._drain_queue_locked()

        with self._proc_lock:
            active_proc = self._proc
            self._proc = None
            if active_proc is not None:
                self._stale_procs.append(active_proc)

        if active_proc is not None:
            with contextlib.suppress(OSError):
                active_proc.terminate()

        if was_running and thread is not None and thread.is_alive():
            thread.join(timeout=1.5)

        self._cleanup_stale_procs()

    def _spawn_process(self) -> subprocess.Popen[bytes] | None:
        if not self._cmd:
            return None
        try:
            return subprocess.Popen(
                self._cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            return None

    def _drain_queue_locked(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    def _close_and_reap(self, proc: subprocess.Popen[bytes]) -> None:
        if proc.stdin is not None:
            with contextlib.suppress(OSError, ValueError):
                proc.stdin.close()
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    proc.wait(timeout=0.3)
        else:
            with contextlib.suppress(OSError):
                proc.wait(timeout=0.1)

    def _cleanup_stale_procs(self) -> None:
        with self._proc_lock:
            stale = self._stale_procs
            self._stale_procs = []
        for proc in stale:
            self._close_and_reap(proc)

    def _ensure_process(self) -> subprocess.Popen[bytes] | None:
        self._cleanup_stale_procs()
        with self._proc_lock:
            proc = self._proc
            if proc is not None and proc.poll() is None and proc.stdin is not None:
                return proc
            if proc is not None:
                self._proc = None
                self._stale_procs.append(proc)
        self._cleanup_stale_procs()
        if self._stop_event.is_set():
            return None
        new_proc = self._spawn_process()
        if new_proc is None:
            return None
        with self._proc_lock:
            if self._stop_event.is_set():
                self._stale_procs.append(new_proc)
                return None
            self._proc = new_proc
        return new_proc

    def _writer_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                if self._restart_requested.is_set():
                    self._restart_requested.clear()
                    if self._ensure_process() is None and not self._stop_event.is_set():
                        with self._state_lock:
                            self._running = False
                        return

                try:
                    chunk_gen, chunk = self._queue.get(timeout=0.02)
                except queue.Empty:
                    self._cleanup_stale_procs()
                    continue

                if self._stop_event.is_set():
                    break

                with self._queue_lock:
                    current_gen = self._generation
                if chunk_gen != current_gen:
                    continue

                proc = self._ensure_process()
                if proc is None or proc.stdin is None:
                    if not self._stop_event.is_set():
                        with self._state_lock:
                            self._running = False
                    return

                try:
                    proc.stdin.write(chunk)
                    proc.stdin.flush()
                except (BrokenPipeError, ValueError, OSError):
                    # Discard broken pipe; if interrupted or stopping, continue cleanly.
                    with self._proc_lock:
                        if self._proc is proc:
                            self._proc = None
                            self._stale_procs.append(proc)
                    self._cleanup_stale_procs()
                    if self._stop_event.is_set():
                        break
                    with self._queue_lock:
                        was_interrupted = chunk_gen != self._generation
                    if was_interrupted or self._restart_requested.is_set():
                        continue
                    # Unexpected player exit: try one respawn and retry this chunk.
                    retry_proc = self._ensure_process()
                    if retry_proc is None or retry_proc.stdin is None:
                        with self._state_lock:
                            self._running = False
                        return
                    try:
                        retry_proc.stdin.write(chunk)
                        retry_proc.stdin.flush()
                    except (BrokenPipeError, ValueError, OSError):
                        with self._state_lock:
                            self._running = False
                        return

                with self._state_lock:
                    self._bytes_played += len(chunk)
        finally:
            with self._proc_lock:
                if self._proc is not None:
                    self._stale_procs.append(self._proc)
                    self._proc = None
            self._cleanup_stale_procs()
            with self._state_lock:
                self._running = False


__all__ = [
    "DEFAULT_QUEUE_MAXSIZE",
    "DEFAULT_SAMPLE_RATE",
    "LiveAudioPlayer",
    "detect_audio_player_cmd",
]
