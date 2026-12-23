"""Unit tests for 4-point bird's-eye floor homography warp, config parsing, and camera integration."""

from __future__ import annotations

import io
import math
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from pc_radio.core.config import load_robot_config
from pc_radio.core.types import CameraConfig
from pc_radio.frontends.camera import PersistentCamera
from pc_radio.frontends.warp import (
    DEFAULT_WARP_PATH,
    FloorWarp,
    load_floor_warp,
    parse_corners_string,
    render_warp_calibration_grid,
    save_floor_warp,
)

SAMPLE_TRAPEZOID = (
    (0.18, 0.22),
    (0.82, 0.22),
    (0.94, 0.88),
    (0.06, 0.88),
)


def _line_intersection(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
) -> tuple[float, float]:
    """Compute exact intersection of lines (p1-p2) and (p3-p4)."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    assert abs(denom) > 1e-12
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return (px, py)


def test_floor_warp_validate_accepts_valid_trapezoid_and_bounds() -> None:
    warp = FloorWarp(corners=SAMPLE_TRAPEZOID, out_width=640, out_height=480, margin=0.08)
    warp.validate()
    assert warp.dest_corners == ((0.08, 0.08), (0.92, 0.08), (0.92, 0.92), (0.08, 0.92))
    assert DEFAULT_WARP_PATH == Path("/tmp/battlebot_warp.json")

    # Boundary margin values [0.0, 0.35] are valid
    FloorWarp(corners=SAMPLE_TRAPEZOID, margin=0.0).validate()
    FloorWarp(corners=SAMPLE_TRAPEZOID, margin=0.35).validate()
    # Frozen dataclass remains hashable
    assert isinstance(hash(warp), int)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        # Wrong number of corners
        {"corners": ((0.1, 0.1), (0.9, 0.1), (0.9, 0.9))},
        {"corners": ((0.1, 0.1), (0.5, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9))},
        # Out-of-range coordinates
        {"corners": ((-0.05, 0.2), (0.8, 0.2), (0.9, 0.9), (0.1, 0.9))},
        {"corners": ((0.1, 0.2), (1.05, 0.2), (0.9, 0.9), (0.1, 0.9))},
        # Non-finite coordinates
        {"corners": ((math.nan, 0.2), (0.8, 0.2), (0.9, 0.9), (0.1, 0.9))},
        {"corners": ((0.1, math.inf), (0.8, 0.2), (0.9, 0.9), (0.1, 0.9))},
        # Duplicate corners
        {"corners": ((0.2, 0.2), (0.2, 0.2), (0.9, 0.9), (0.1, 0.9))},
        # All 4 collinear
        {"corners": ((0.1, 0.1), (0.3, 0.3), (0.6, 0.6), (0.9, 0.9))},
        # 3 collinear points (degenerate triangle)
        {"corners": ((0.1, 0.2), (0.5, 0.2), (0.9, 0.2), (0.5, 0.8))},
        # Reversed winding order (CCW: TL, BL, BR, TR)
        {"corners": ((0.18, 0.22), (0.06, 0.88), (0.94, 0.88), (0.82, 0.22))},
        # Bowtie / self-intersecting quad (TL, BR, TR, BL)
        {"corners": ((0.18, 0.22), (0.94, 0.88), (0.82, 0.22), (0.06, 0.88))},
        # Invalid dimensions
        {"corners": SAMPLE_TRAPEZOID, "out_width": 0},
        {"corners": SAMPLE_TRAPEZOID, "out_height": -480},
        {"corners": SAMPLE_TRAPEZOID, "out_width": True},
        # Invalid margins
        {"corners": SAMPLE_TRAPEZOID, "margin": -0.01},
        {"corners": SAMPLE_TRAPEZOID, "margin": 0.36},
        {"corners": SAMPLE_TRAPEZOID, "margin": math.nan},
    ],
)
def test_floor_warp_validate_rejects_invalid_inputs(bad_kwargs: dict[str, Any]) -> None:
    warp = FloorWarp(**bad_kwargs)
    with pytest.raises(ValueError):
        warp.validate()


def test_parse_corners_string_valid_and_invalid() -> None:
    raw = "0.18,0.22;0.82,0.22;0.94,0.88;0.06,0.88"
    parsed = parse_corners_string(raw)
    assert parsed == SAMPLE_TRAPEZOID
    assert FloorWarp.parse_corners_string(f"  {raw.replace(';', ' ; ')}  ") == SAMPLE_TRAPEZOID

    for bad in (
        "",
        "0.1,0.2;0.8,0.2;0.9,0.9",
        "0.1,0.2;0.8,0.2;0.9,0.9;0.1,0.9;0.5,0.5",
        "0.1,0.2,0.3;0.8,0.2;0.9,0.9;0.1,0.9",
        "abc,0.2;0.8,0.2;0.9,0.9;0.1,0.9",
        "1.2,0.2;0.8,0.2;0.9,0.9;0.1,0.9",
        "-0.1,0.2;0.8,0.2;0.9,0.9;0.1,0.9",
    ):
        with pytest.raises(ValueError):
            parse_corners_string(bad)


def test_to_dict_from_dict_and_json_persistence_round_trip(tmp_path: Path) -> None:
    warp = FloorWarp(corners=SAMPLE_TRAPEZOID, out_width=800, out_height=600, margin=0.12)
    payload = warp.to_dict()
    assert payload == {
        "corners": [[0.18, 0.22], [0.82, 0.22], [0.94, 0.88], [0.06, 0.88]],
        "out_width": 800,
        "out_height": 600,
        "margin": 0.12,
    }
    restored = FloorWarp.from_dict(payload)
    assert restored == warp

    # Defaults for optional keys
    minimal = FloorWarp.from_dict({"corners": payload["corners"]})
    assert minimal.out_width == 640
    assert minimal.out_height == 480
    assert minimal.margin == 0.08

    # Missing file returns None
    warp_path = tmp_path / "nested" / "battlebot_warp.json"
    assert load_floor_warp(warp_path) is None

    # Atomic save + reload
    saved = save_floor_warp(warp, warp_path)
    assert saved == warp_path.resolve()
    assert warp_path.is_file()
    assert load_floor_warp(warp_path) == warp
    # No stray .tmp files left behind
    assert list(warp_path.parent.glob("*.tmp")) == []

    # Invalid warp refuses to save
    bad_warp = FloorWarp(corners=((0.1, 0.1), (0.2, 0.2), (0.3, 0.3), (0.4, 0.4)))
    with pytest.raises(ValueError):
        save_floor_warp(bad_warp, tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()


def test_pure_python_projective_map_point_corners_and_perspective_center() -> None:
    margin = 0.08
    warp = FloorWarp(corners=SAMPLE_TRAPEZOID, margin=margin)
    tl, tr, br, bl = SAMPLE_TRAPEZOID

    expected_dst = [
        (margin, margin),
        (1.0 - margin, margin),
        (1.0 - margin, 1.0 - margin),
        (margin, 1.0 - margin),
    ]
    for src, dst in zip(SAMPLE_TRAPEZOID, expected_dst, strict=True):
        mx, my = warp.map_point(*src)
        assert mx == pytest.approx(dst[0], abs=1e-9)
        assert my == pytest.approx(dst[1], abs=1e-9)

    # Diagonal intersection is the exact projective center of the floor rectangle -> (0.5, 0.5)
    persp_cx, persp_cy = _line_intersection(tl, br, tr, bl)
    # For a tilted camera, the perspective center sits higher in the image than the naive midpoint
    naive_mid_y = 0.5 * (tl[1] + bl[1])
    assert persp_cy < naive_mid_y

    out_cx, out_cy = warp.map_point(persp_cx, persp_cy)
    assert out_cx == pytest.approx(0.5, abs=1e-9)
    assert out_cy == pytest.approx(0.5, abs=1e-9)

    # Arithmetic midpoint in image Y maps past 0.5 in bird's-eye space (verifying foreshortening fix!)
    _, mid_v = warp.map_point(0.5, naive_mid_y)
    assert mid_v > 0.5


def test_pure_python_map_point_skewed_asymmetric_quad_and_zero_margin() -> None:
    skewed = (
        (0.24, 0.16),
        (0.79, 0.23),
        (0.95, 0.84),
        (0.08, 0.91),
    )
    warp = FloorWarp(corners=skewed, margin=0.0)
    assert warp.map_point(*skewed[0]) == pytest.approx((0.0, 0.0), abs=1e-9)
    assert warp.map_point(*skewed[1]) == pytest.approx((1.0, 0.0), abs=1e-9)
    assert warp.map_point(*skewed[2]) == pytest.approx((1.0, 1.0), abs=1e-9)
    assert warp.map_point(*skewed[3]) == pytest.approx((0.0, 1.0), abs=1e-9)

    persp_center = _line_intersection(skewed[0], skewed[2], skewed[1], skewed[3])
    assert warp.map_point(*persp_center) == pytest.approx((0.5, 0.5), abs=1e-9)


def test_warp_and_grid_graceful_noop_without_opencv_or_pillow(tmp_path: Path) -> None:
    warp = FloorWarp(corners=SAMPLE_TRAPEZOID)
    sentinel = object()
    assert warp.warp_bgr(sentinel) is sentinel
    assert warp.warp_bgr(None) is None

    raw_jpeg = b"\xff\xd8\xff\xe0FAKE_JPEG_DATA\xff\xd9"
    assert warp.warp_jpeg(raw_jpeg) == raw_jpeg

    out_path = tmp_path / "grid.jpg"
    grid_bytes = render_warp_calibration_grid(
        raw_jpeg, corners=SAMPLE_TRAPEZOID, save_path=out_path
    )
    assert grid_bytes == raw_jpeg
    assert out_path.read_bytes() == raw_jpeg


def test_warp_opencv_caching_and_neutral_grey_border(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify OpenCV homography matrix caching, borderValue=(90,90,90), and warp_jpeg pipeline."""
    get_persp_calls: list[tuple[Any, Any]] = []
    warp_calls: list[dict[str, Any]] = []

    class _FakeArray:
        def __init__(self, shape: tuple[int, ...], payload: bytes = b"") -> None:
            self.shape = shape
            self._payload = payload

        def tobytes(self) -> bytes:
            return self._payload

    fake_np = types.ModuleType("numpy")
    fake_np.float32 = "float32"  # type: ignore[attr-defined]
    fake_np.uint8 = "uint8"  # type: ignore[attr-defined]
    fake_np.array = lambda data, dtype=None: (data, dtype)  # type: ignore[attr-defined]
    fake_np.frombuffer = lambda buf, dtype=None: _FakeArray((len(buf),), bytes(buf))  # type: ignore[attr-defined]

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.INTER_LINEAR = 1  # type: ignore[attr-defined]
    fake_cv2.BORDER_CONSTANT = 0  # type: ignore[attr-defined]
    fake_cv2.IMREAD_COLOR = 1  # type: ignore[attr-defined]
    fake_cv2.IMWRITE_JPEG_QUALITY = 1  # type: ignore[attr-defined]

    def _fake_get_persp(src: Any, dst: Any) -> str:
        get_persp_calls.append((src, dst))
        return f"H_{len(get_persp_calls)}"

    def _fake_warp_persp(
        img: Any, matrix: Any, dsize: tuple[int, int], **kwargs: Any
    ) -> _FakeArray:
        warp_calls.append({"matrix": matrix, "dsize": dsize, **kwargs})
        return _FakeArray((dsize[1], dsize[0], 3), b"WARPED_IMG")

    fake_cv2.getPerspectiveTransform = _fake_get_persp  # type: ignore[attr-defined]
    fake_cv2.warpPerspective = _fake_warp_persp  # type: ignore[attr-defined]
    fake_cv2.imdecode = lambda arr, flag: _FakeArray((480, 640, 3))  # type: ignore[attr-defined]
    fake_cv2.imencode = lambda ext, img, params: (True, _FakeArray((12,), b"\xff\xd8WARPED\xff\xd9"))  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    warp = FloorWarp(corners=SAMPLE_TRAPEZOID, out_width=640, out_height=480, margin=0.08)
    frame_640 = _FakeArray((480, 640, 3))

    out1 = warp.warp_bgr(frame_640)
    out2 = warp.warp_bgr(frame_640)
    assert out1.shape == (480, 640, 3)
    assert out2.shape == (480, 640, 3)
    # Cached for same (640, 480) source size!
    assert len(get_persp_calls) == 1
    assert warp_calls[0]["matrix"] == "H_1"
    assert warp_calls[1]["matrix"] == "H_1"
    assert warp_calls[0]["borderMode"] == fake_cv2.BORDER_CONSTANT
    assert warp_calls[0]["borderValue"] == (90, 90, 90)
    assert warp_calls[0]["dsize"] == (640, 480)

    # New source resolution computes a new cached matrix
    frame_320 = _FakeArray((240, 320, 3))
    warp.warp_bgr(frame_320)
    assert len(get_persp_calls) == 2
    assert warp_calls[2]["matrix"] == "H_2"

    # warp_jpeg decodes, warps (reusing cached 640x480 matrix), and re-encodes
    warped_jpg = warp.warp_jpeg(b"\xff\xd8RAW\xff\xd9", jpeg_quality=80)
    assert warped_jpg == b"\xff\xd8WARPED\xff\xd9"
    assert len(get_persp_calls) == 2


def test_render_warp_calibration_grid_opencv_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Smoke-test OpenCV grid + green quadrilateral drawing path with a lightweight mock cv2."""
    drawn_lines: list[tuple[Any, ...]] = []
    drawn_texts: list[str] = []
    drawn_circles: list[tuple[Any, ...]] = []

    class _FakeImg:
        def __init__(self, shape: tuple[int, ...], payload: bytes = b"") -> None:
            self.shape = shape
            self._payload = payload

        def copy(self) -> _FakeImg:
            return _FakeImg(self.shape, self._payload)

        def tobytes(self) -> bytes:
            return self._payload

    fake_np = types.ModuleType("numpy")
    fake_np.uint8 = "uint8"  # type: ignore[attr-defined]
    fake_np.frombuffer = lambda buf, dtype=None: _FakeImg((len(buf),), bytes(buf))  # type: ignore[attr-defined]

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.IMREAD_COLOR = 1  # type: ignore[attr-defined]
    fake_cv2.INTER_LINEAR = 1  # type: ignore[attr-defined]
    fake_cv2.FONT_HERSHEY_SIMPLEX = 0  # type: ignore[attr-defined]
    fake_cv2.LINE_AA = 16  # type: ignore[attr-defined]
    fake_cv2.IMWRITE_JPEG_QUALITY = 1  # type: ignore[attr-defined]
    fake_cv2.imdecode = lambda arr, flag: _FakeImg((240, 320, 3))  # type: ignore[attr-defined]
    fake_cv2.resize = lambda img, dsize, interpolation=None: _FakeImg((dsize[1], dsize[0], 3))  # type: ignore[attr-defined]
    fake_cv2.line = lambda img, p1, p2, color, thickness=1, *args: drawn_lines.append((p1, p2, color))  # type: ignore[attr-defined]
    fake_cv2.addWeighted = lambda *args: None  # type: ignore[attr-defined]
    fake_cv2.rectangle = lambda *args: None  # type: ignore[attr-defined]
    fake_cv2.putText = lambda img, text, *args: drawn_texts.append(text)  # type: ignore[attr-defined]
    fake_cv2.circle = lambda img, center, radius, color, *args: drawn_circles.append((center, color))  # type: ignore[attr-defined]
    fake_cv2.imencode = lambda ext, img, params: (True, _FakeImg((10,), b"\xff\xd8GRID\xff\xd9"))  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    save_path = tmp_path / "calib_grid.jpg"
    out = render_warp_calibration_grid(
        b"\xff\xd8RAW\xff\xd9", corners=SAMPLE_TRAPEZOID, save_path=save_path
    )
    assert out == b"\xff\xd8GRID\xff\xd9"
    assert save_path.read_bytes() == b"\xff\xd8GRID\xff\xd9"
    # 9 vertical + 9 horizontal grid lines + 4 closed green quad edges = 22 lines
    assert len(drawn_lines) == 22
    assert any(color == (60, 255, 60) for _, _, color in drawn_lines)
    for label in ("0.1", "0.5", "0.9", "TL(0.18,0.22)", "BR(0.94,0.88)"):
        assert label in drawn_texts
    assert len(drawn_circles) == 8  # 4 corners x (fill + outline)


def test_camera_config_and_toml_loader_with_and_without_warp(tmp_path: Path) -> None:
    # Existing combat_bot.toml stays 100% backward-compatible
    default_cfg = load_robot_config()
    assert default_cfg.camera.floor_corners is None
    assert default_cfg.camera.warp_file == ""

    base_toml = """
[robot]
name = "test-bot"

[ppm]
gpio = 18
channel_count = 6
frame_length_us = 20000
pulse_length_us = 400
positive_polarity = false
burst_frames = 2
tx_rate_hz = 50.0

[safety]
neutral_tolerance = 0.05

[channels.steering]
index = 1
mode = "bipolar"
safe_us = 1500

[channels.throttle]
index = 2
mode = "bipolar"
safe_us = 1500

[channels.weapon]
index = 3
mode = "unipolar"
safe_us = 1000
"""
    # With floor_corners + warp_file
    toml_with_warp = tmp_path / "with_warp.toml"
    toml_with_warp.write_text(
        base_toml
        + """
[camera]
width = 640
height = 480
floor_corners = [[0.18, 0.22], [0.82, 0.22], [0.94, 0.88], [0.06, 0.88]]
warp_file = "/tmp/custom_warp.json"
""",
        encoding="utf-8",
    )
    cfg = load_robot_config(toml_with_warp)
    assert cfg.camera.floor_corners == SAMPLE_TRAPEZOID
    assert cfg.camera.warp_file == "/tmp/custom_warp.json"

    # Without warp keys
    toml_plain = tmp_path / "plain.toml"
    toml_plain.write_text(base_toml + "\n[camera]\nwidth = 640\nheight = 480\n", encoding="utf-8")
    plain_cfg = load_robot_config(toml_plain)
    assert plain_cfg.camera.floor_corners is None
    assert plain_cfg.camera.warp_file == ""

    # Invalid floor_corners rejected during config validation
    toml_bad = tmp_path / "bad_warp.toml"
    toml_bad.write_text(
        base_toml
        + """
[camera]
floor_corners = [[0.1, 0.1], [0.5, 0.5], [0.9, 0.9], [0.2, 0.2]]
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_robot_config(toml_bad)


def test_persistent_camera_warp_init_and_live_toggle(tmp_path: Path) -> None:
    # Default: disabled
    cam_default = PersistentCamera()
    assert cam_default.floor_warp is None
    assert cam_default.warp_enabled is False

    # Explicit FloorWarp
    explicit_warp = FloorWarp(corners=SAMPLE_TRAPEZOID, out_width=640, out_height=480, margin=0.1)
    cam_explicit = PersistentCamera(CameraConfig(), floor_warp=explicit_warp)
    assert cam_explicit.floor_warp == explicit_warp
    assert cam_explicit.warp_enabled is True

    # Auto-init from CameraConfig.floor_corners
    cam_from_corners = PersistentCamera(CameraConfig(floor_corners=SAMPLE_TRAPEZOID))
    assert cam_from_corners.warp_enabled is True
    assert cam_from_corners.floor_warp is not None
    assert cam_from_corners.floor_warp.corners == SAMPLE_TRAPEZOID

    # Auto-init from CameraConfig.warp_file (missing -> disabled, present -> loaded)
    warp_file = tmp_path / "arena_warp.json"
    cam_missing = PersistentCamera(CameraConfig(warp_file=str(warp_file)))
    assert cam_missing.warp_enabled is False
    assert cam_missing.floor_warp is None

    save_floor_warp(explicit_warp, warp_file)
    cam_from_file = PersistentCamera(CameraConfig(warp_file=str(warp_file)))
    assert cam_from_file.warp_enabled is True
    assert cam_from_file.floor_warp == explicit_warp

    # Runtime thread-safe toggle
    cam_from_file.set_floor_warp(None)
    assert cam_from_file.warp_enabled is False
    assert cam_from_file.floor_warp is None

    cam_from_file.set_floor_warp(explicit_warp)
    assert cam_from_file.warp_enabled is True
    assert cam_from_file.floor_warp == explicit_warp

    # Rejects invalid warp in set_floor_warp
    with pytest.raises(ValueError):
        cam_from_file.set_floor_warp(
            FloorWarp(corners=((0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (0.2, 0.2)))
        )


def test_persistent_camera_reader_loops_apply_floor_warp() -> None:
    """Verify both OpenCV and ffmpeg reader loops invoke floor warp before publishing RawFrame."""

    class _SpyWarp(FloorWarp):
        def __init__(self) -> None:
            super().__init__(corners=SAMPLE_TRAPEZOID, out_width=640, out_height=480)
            object.__setattr__(self, "bgr_calls", 0)
            object.__setattr__(self, "jpeg_calls", 0)

        def warp_bgr(self, bgr: Any) -> Any:
            object.__setattr__(self, "bgr_calls", getattr(self, "bgr_calls") + 1)

            class _WarpedFrame:
                shape = (480, 640, 3)
                tag = "warped"

            return _WarpedFrame()

        def warp_jpeg(self, jpeg_bytes: bytes, *, jpeg_quality: int = 82) -> bytes:
            object.__setattr__(self, "jpeg_calls", getattr(self, "jpeg_calls") + 1)
            return b"\xff\xd8WARPED_FFMPEG\xff\xd9"

    # 1) OpenCV reader loop path
    spy_cv = _SpyWarp()
    cam_cv = PersistentCamera(CameraConfig(), floor_warp=spy_cv)

    class _FakeCap:
        def __init__(self) -> None:
            self.reads = 0

        def grab(self) -> bool:
            return self.reads == 0

        def retrieve(self) -> tuple[bool, Any]:
            self.reads += 1
            cam_cv._stop_event.set()  # noqa: SLF001

            class _RawBgr:
                shape = (240, 320, 3)

            return True, _RawBgr()

    cam_cv._cap = _FakeCap()  # noqa: SLF001
    cam_cv._opencv_reader_loop()  # noqa: SLF001
    assert getattr(spy_cv, "bgr_calls") == 1
    assert cam_cv._latest_frame is not None  # noqa: SLF001
    assert cam_cv._latest_frame.width == 640  # noqa: SLF001
    assert cam_cv._latest_frame.height == 480  # noqa: SLF001
    assert getattr(cam_cv._latest_frame.bgr, "tag", None) == "warped"  # noqa: SLF001

    # 2) ffmpeg reader loop path
    spy_ff = _SpyWarp()
    cam_ff = PersistentCamera(CameraConfig(stream_width=320, stream_height=240), floor_warp=spy_ff)

    class _FakeProc:
        stdout = io.BytesIO(b"\xff\xd8RAW_FFMPEG\xff\xd9")
        stderr = io.BytesIO(b"")

    cam_ff._proc = _FakeProc()  # type: ignore[assignment]  # noqa: SLF001
    cam_ff._ffmpeg_reader_loop()  # noqa: SLF001
    assert getattr(spy_ff, "jpeg_calls") == 1
    assert cam_ff._latest_frame is not None  # noqa: SLF001
    assert cam_ff._latest_frame.jpeg == b"\xff\xd8WARPED_FFMPEG\xff\xd9"  # noqa: SLF001
    assert cam_ff._latest_frame.width == 640  # noqa: SLF001
    assert cam_ff._latest_frame.height == 480  # noqa: SLF001
