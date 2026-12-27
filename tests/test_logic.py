"""Kiểm thử logic không cần camera. Chạy: python tests/test_logic.py  (hoặc pytest)."""
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config  # noqa: E402
import db  # noqa: E402
import geometry as G  # noqa: E402
from filters import LastSavgol, OneEuro  # noqa: E402
from gestures import GestureEngine  # noqa: E402

config.HEAD_MODEL_FILE = None  # test không bao giờ đọc/ghi head_model.npy thật của người dùng

W, H = 640, 480
DT = 1 / 30.0
P = dict(ear_threshold=0.20, mar_threshold=0.55, dwell_time=0.25)


# ---------- dựng khuôn mặt tổng hợp ----------
def project(model, yaw_deg=0.0, pitch_deg=0.0, tz=600.0):
    """Quay mô hình quanh trục y (yaw) rồi trục x (pitch), tịnh tiến ra xa camera, chiếu về ảnh."""
    a, b = np.radians(yaw_deg), np.radians(pitch_deg)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    pts = (rx @ ry @ model.T).T + np.array([0, 0, tz])
    f = float(W)
    return np.stack([f * pts[:, 0] / pts[:, 2] + W / 2, f * pts[:, 1] / pts[:, 2] + H / 2], axis=1)


def face_px(yaw=0.0, pitch=0.0, left_closed=False, right_closed=False, mouth_open=False):
    px = np.zeros((478, 3))
    proj = project(G.MODEL_3D, yaw, pitch)
    px[G.PNP_IDX, :2] = proj
    corner = {i: proj[k] for k, i in enumerate(G.PNP_IDX)}

    def eye(idx, p1, closed):
        hgt = 0.5 if closed else 6.0
        offs = [(0, 0), (10, -hgt), (20, -hgt), (30, 0), (20, hgt), (10, hgt)]
        for i, (dx, dy) in zip(idx, offs):
            px[i, :2] = (p1[0] + dx, p1[1] + dy)
        return p1

    # mắt phải của MediaPipe: P1 = điểm 33 (khóe ngoài, bên trái ảnh); mắt trái: P4 = điểm 263 (bên phải ảnh)
    r1 = eye(G.EYE_MP_RIGHT, corner[33], left_closed)
    l1 = eye(G.EYE_MP_LEFT, corner[263] - np.array([30.0, 0.0]), right_closed)
    # hướng nhìn: mí trên/dưới và tâm mống mắt ở giữa hốc mắt
    for (a, b, top, bot, iris), p1 in zip(G.GAZE_EYES, (r1, l1)):
        px[top, :2] = (p1[0] + 15, p1[1] - 6)
        px[bot, :2] = (p1[0] + 15, p1[1] + 6)
        px[iris, :2] = (p1[0] + 15, p1[1])
    mh = 12.0 if mouth_open else 1.0
    mpts = [(0, 0), (10, -mh), (20, -mh), (30, -mh), (40, 0), (30, mh), (20, mh), (10, mh)]
    cx, cy = W / 2, H / 2
    for i, (x, y) in zip(G.MOUTH, mpts):
        px[i, :2] = (cx - 20 + x, cy + 120 + y)
    return px


def test_ear_mar_values():
    px = face_px()
    assert abs(G.ear(px, G.EYE_MP_RIGHT) - 0.4) < 1e-6          # (12+12)/(2*30)
    px = face_px(left_closed=True)
    assert G.ear(px, G.EYE_MP_RIGHT) < 0.05
    assert abs(G.mar(face_px()) - (3 * 2.0) / (3 * 40.0)) < 1e-6
    assert G.mar(face_px(mouth_open=True)) > 0.55


def test_head_pose_signs_and_size():
    base_nose_dy = None
    for yaw in (-20, 15):
        img = project(G.MODEL_3D, yaw_deg=yaw)
        nose_dx = img[0, 0] - (img[2, 0] + img[3, 0]) / 2          # mũi so với trung điểm hai khóe mắt
        px = np.zeros((478, 3)); px[G.PNP_IDX, :2] = img
        got_yaw, got_pitch = G.head_pose(px, W, H)
        assert np.sign(got_yaw) == np.sign(nose_dx), (yaw, got_yaw, nose_dx)   # yaw>0: mũi sang phải ảnh
        assert abs(abs(got_yaw) - abs(yaw)) < 2.0, (yaw, got_yaw)
        assert abs(got_pitch) < 2.0
    img0 = project(G.MODEL_3D)
    base_nose_dy = img0[0, 1] - (img0[2, 1] + img0[3, 1]) / 2
    for pitch in (-15, 12):
        img = project(G.MODEL_3D, pitch_deg=pitch)
        dy = (img[0, 1] - (img[2, 1] + img[3, 1]) / 2) - base_nose_dy   # >0: mũi xuống thấp hơn so với mắt
        px = np.zeros((478, 3)); px[G.PNP_IDX, :2] = img
        got_yaw, got_pitch = G.head_pose(px, W, H)
        assert np.sign(got_pitch) == np.sign(dy), (pitch, got_pitch, dy)
        assert abs(abs(got_pitch) - abs(pitch)) < 2.0, (pitch, got_pitch)
        assert abs(got_yaw) < 2.0


def test_map_to_screen_center_and_clip():
    assert G.map_to_screen(0, 0, 1.25, 1920, 1080) == (960.0, 540.0)
    x, y = G.map_to_screen(5, -5, 1.25, 1920, 1080)
    assert x == 1919 and y == 0


def test_one_euro_reduces_jitter_and_tracks_step():
    rng = np.random.default_rng(0)
    f = OneEuro(mincutoff=config.one_euro_mincutoff(0.35))
    raw, out = [], []
    for k in range(300):
        v = 500 + rng.normal(0, 3)
        raw.append(v); out.append(f.filter(v, k * DT))
    assert np.std(out[60:]) < 0.5 * np.std(raw[60:])
    f = OneEuro(mincutoff=config.one_euro_mincutoff(0.35))
    for k in range(30):
        f.filter(0.0, k * DT)
    y = 0
    for k in range(30, 45):                                       # nhảy bước 500 px, 0.5 s
        y = f.filter(500.0, k * DT)
    assert abs(y - 500) < 25, y


def test_savgol_last_point():
    s = LastSavgol()
    assert all(abs(s.push(0.3) - 0.3) < 1e-9 for _ in range(8))
    s = LastSavgol()
    out = [s.push(0.1 * k) for k in range(10)]
    assert abs(out[-1] - 0.9) < 1e-9                              # đa thức bậc 2 khớp chính xác đường thẳng


# ---------- cử chỉ ----------
def run(segs, params=P, engine=None):
    """segs: [(giây, ear_l, ear_r, mar, pitch_n)]. Trả về [(t, event)], danh sách freeze, các status."""
    e = engine or GestureEngine()
    t, evs, frz, sts = 0.0, [], [], []
    for dur, el, er, m, pn in segs:
        for _ in range(int(round(dur / DT))):
            ev, st, fr = e.update(t, el, er, m, pn, params)
            evs += [(round(t, 2), x) for x in ev]
            frz.append(fr); sts.append(st)
            t += DT
    return evs, frz, sts


OPEN = (0.3, 0.3, 0.1, 0.0)
LW = (0.1, 0.3, 0.1, 0.0)    # nháy mắt trái (người dùng)
RW = (0.3, 0.1, 0.1, 0.0)
BOTH = (0.1, 0.1, 0.1, 0.0)


def s(dur, st):
    return (dur,) + st


def names(evs):
    return [e for _, e in evs]


def test_left_click_after_wait():
    evs, _, _ = run([s(0.5, OPEN), s(0.4, LW), s(1.0, OPEN)])
    assert names(evs) == ["left_click"]
    assert evs[0][0] < 0.5 + 0.4 + 0.1                            # click ngay khi mở mắt, không chờ
    old = config.LEFT_CLICK_INSTANT
    config.LEFT_CLICK_INSTANT = False
    try:
        evs, _, _ = run([s(0.5, OPEN), s(0.4, LW), s(1.0, OPEN)])
        assert names(evs) == ["left_click"]
        assert evs[0][0] >= 0.5 + 0.4 + config.DOUBLE_GAP_S - 0.1  # kiểu cũ: chờ hết thời gian nháy đúp
    finally:
        config.LEFT_CLICK_INSTANT = old


def test_double_click():
    evs, _, _ = run([s(0.5, OPEN), s(0.4, LW), s(0.2, OPEN), s(0.4, LW), s(1.0, OPEN)])
    assert names(evs) == ["left_click", "double_click"], evs       # click ngay, lần 2 gửi thêm thành nháy đúp
    old = config.LEFT_CLICK_INSTANT
    config.LEFT_CLICK_INSTANT = False
    try:
        evs, _, _ = run([s(0.5, OPEN), s(0.4, LW), s(0.2, OPEN), s(0.4, LW), s(1.0, OPEN)])
        assert names(evs) == ["double_click"]
    finally:
        config.LEFT_CLICK_INSTANT = old


def test_mouse_scroll_uses_wheel_notches_and_double_click_adds_one_click():
    from vision import Mouse

    class FakePG:
        def __init__(self):
            self.calls = []

        def scroll(self, n):
            self.calls.append(("scroll", n))

        def click(self, button="left"):
            self.calls.append(("click", button))

        def doubleClick(self):
            self.calls.append(("doubleClick",))

        def rightClick(self):
            self.calls.append(("rightClick",))

    m = Mouse(dry_run=True)
    m._pg = FakePG()
    m.do("scroll:+1")
    m.do("scroll:-1")
    step = config.SCROLL_WHEEL_DELTA if os.name == "nt" else 1
    assert m._pg.calls == [("scroll", step), ("scroll", -step)], m._pg.calls
    m._pg.calls.clear()
    m.do("left_click")
    m.do("double_click")                                           # ngay sau click đầu: chỉ thêm 1 click
    m._last_left_click = -1e9
    m.do("double_click")                                           # quá thời gian nháy đúp: gửi nháy đúp đủ
    assert m._pg.calls == [("click", "left"), ("click", "left"), ("doubleClick",)], m._pg.calls


def test_two_far_winks_are_two_clicks():
    evs, _, _ = run([s(0.5, OPEN), s(0.4, LW), s(0.8, OPEN), s(0.4, LW), s(1.0, OPEN)])
    assert names(evs) == ["left_click", "left_click"]


def test_right_click():
    evs, _, _ = run([s(0.5, OPEN), s(0.4, RW), s(1.0, OPEN)])
    assert names(evs) == ["right_click"]


def test_physiological_blink_ignored():
    evs, _, _ = run([s(0.5, OPEN), s(0.3, BOTH), s(1.0, OPEN)])
    assert evs == []
    evs, _, _ = run([s(0.5, OPEN), s(0.7, BOTH), s(1.0, OPEN)])
    assert evs == []


EYES_MOUTH = (0.05, 0.05, 0.9, 0.0)   # 2 mắt nhắm chặt + miệng há
MOUTH = (0.3, 0.3, 0.9, 0.0)          # mắt mở + miệng há, đầu thẳng
EYES = (0.05, 0.05, 0.1, 0.0)         # 2 mắt nhắm chặt, miệng khép


def test_pause_on_two_seconds_closed():
    # Chỉ nhắm 2 mắt (nghỉ mắt) hoặc EAR <= 0.01 (mờ/mất landmark): KHÔNG tạm dừng
    evs_eyes, _, _ = run([s(0.5, OPEN), s(4.0, EYES), s(0.5, OPEN)])
    assert evs_eyes == [], evs_eyes
    evs_zero, _, _ = run([s(0.5, OPEN), s(2.5, (0.0, 0.0, 0.9, 0.0)), s(0.5, OPEN)])
    assert evs_zero == [], evs_zero
    # Chỉ há miệng, đầu thẳng 2 s (ngáp / nói chuyện): KHÔNG tạm dừng
    evs_mouth, _, _ = run([s(0.3, OPEN), s(2.0, MOUTH), s(0.3, OPEN)])
    assert evs_mouth == [], evs_mouth
    # Há miệng cuộn trang (pitch_n = 0.5) trong 2.0 s -> chỉ cuộn, KHÔNG phát pause
    evs_scroll, _, _ = run([s(0.2, OPEN), s(2.0, (0.3, 0.3, 0.9, 0.5)), s(0.5, OPEN)])
    assert evs_scroll and all(e.startswith("scroll:-") for e in names(evs_scroll)), evs_scroll
    # Nhắm 2 mắt TRƯỚC 0.4 s rồi há miệng giữ 1.2 s -> đúng 1 sự kiện pause
    evs_pause, _, _ = run([s(0.3, OPEN), s(0.4, EYES), s(1.2, EYES_MOUTH), s(0.3, OPEN)])
    assert names(evs_pause) == ["pause"], evs_pause
    # Giữ cử chỉ ghép tới 4 s -> vẫn chỉ 1 lần bật/tắt
    evs_long, _, _ = run([s(0.3, OPEN), s(0.4, EYES), s(4.0, EYES_MOUTH), s(0.3, OPEN)])
    assert names(evs_long) == ["pause"], evs_long
    # Nhắm mắt và há miệng CÙNG LÚC (không theo thứ tự) -> không tính
    evs_same, _, _ = run([s(0.3, OPEN), s(2.0, EYES_MOUTH), s(0.3, OPEN)])
    assert evs_same == [], evs_same


def test_pause_combo_progress_and_release_lock():
    e = GestureEngine()
    t = 0.0
    for st, dur in ((OPEN, 0.3), (EYES, 0.4), (EYES_MOUTH, 0.5)):
        for _ in range(int(round(dur / DT))):
            e.update(t, *st, P)
            t += DT
    assert 0.3 < e.pause_progress < 0.8, e.pause_progress       # thanh tiến độ chạy theo cử chỉ ghép
    evs = []
    for st, dur in ((EYES_MOUTH, 0.7), (EYES, 0.3), (OPEN, 0.3), (EYES, 0.4), (EYES_MOUTH, 1.2), (OPEN, 0.3)):
        for _ in range(int(round(dur / DT))):
            ev, _, _ = e.update(t, *st, P)
            evs += ev
            t += DT
    assert evs == ["pause", "pause"] and e.pause_progress == 0.0, (evs, e.pause_progress)


def test_pause_combo_rejects_yawn_talk_and_laugh():
    cases = {
        # Ngáp: há miệng trước rồi mắt mới nhắm chặt 2.5 s
        "ngáp đầu thẳng": [s(0.5, OPEN), s(0.5, MOUTH), s(2.5, EYES_MOUTH), s(0.5, MOUTH), s(0.5, OPEN)],
        # Ngáp ngửa đầu 5°
        "ngáp ngửa đầu": [s(0.5, OPEN), s(0.6, (0.3, 0.3, 0.9, -5 / 14)), s(1.8, (0.05, 0.05, 0.9, -5 / 14)),
                          s(0.6, (0.3, 0.3, 0.9, -5 / 14)), s(0.5, OPEN)],
        # Nói chuyện: miệng đóng/mở liên tục, chớp mắt xen giữa
        "nói + chớp": [s(0.3, OPEN)] + [s(0.2, MOUTH), s(0.15, OPEN), s(0.15, (0.05, 0.05, 0.9, 0.0)),
                                       s(0.2, OPEN)] * 6,
        # Cười lớn: miệng há, mắt híp (chưa nhắm chặt)
        "cười lớn": [s(0.3, OPEN), s(2.0, (0.17, 0.17, 0.9, 0.0)), s(0.3, OPEN)],
    }
    for name, segs in cases.items():
        evs, _, _ = run(segs)
        assert "pause" not in names(evs), (name, evs)
        assert not any(e in ("left_click", "right_click", "double_click") for e in names(evs)), (name, evs)


def test_mouth_only_pause_kept_behind_flag():
    old = config.MOUTH_PAUSE_ENABLED
    config.MOUTH_PAUSE_ENABLED = True
    try:
        evs, _, _ = run([s(0.3, OPEN), s(1.7, MOUTH), s(0.5, MOUTH), s(0.3, OPEN)])
        assert names(evs) == ["pause"], evs
    finally:
        config.MOUTH_PAUSE_ENABLED = old


def run_fps(segs, fps, params=P):
    e, t, dt, evs = GestureEngine(), 0.0, 1.0 / fps, []
    for dur, el, er, m, pn in segs:
        for _ in range(max(1, int(round(dur / dt)))):
            ev, _, _ = e.update(t, el, er, m, pn, params)
            evs += ev
            t += dt
    return evs


def test_no_false_click_from_squint_blink_tail_or_scroll():
    p = dict(P, dwell_time=0.13)
    for fps in (30, 15):
        # Cười / nheo lệch một bên (0.17 với tau 0.20) giữ 0.5 s: không nhắm hẳn -> không click
        assert run_fps([s(0.5, OPEN), s(0.5, (0.17, 0.24, 0.1, 0.0)), s(1.0, OPEN)], fps, p) == [], fps
        # Chớp 2 mắt, mắt trái mở lại chậm hơn 0.2 s -> không phải nháy
        assert run_fps([s(0.5, OPEN), s(0.2, (0.05, 0.05, 0.1, 0.0)), s(0.2, (0.05, 0.3, 0.1, 0.0)),
                        s(1.0, OPEN)], fps, p) == [], fps
        # Đang há miệng cuộn trang thì nháy trái: chỉ cuộn, không click
        evs = run_fps([s(0.3, OPEN), s(0.5, (0.3, 0.3, 0.9, 0.5)), s(0.4, (0.05, 0.3, 0.9, 0.5)),
                       s(0.3, (0.3, 0.3, 0.9, 0.5)), s(1.0, OPEN)], fps, p)
        assert evs and all(e.startswith("scroll:") for e in evs), (fps, evs)
        # Nháy thật vẫn ra click
        assert run_fps([s(0.5, OPEN), s(0.3, (0.05, 0.3, 0.1, 0.0)), s(1.0, OPEN)], fps, p) == ["left_click"], fps
        assert run_fps([s(0.5, OPEN), s(0.3, (0.3, 0.05, 0.1, 0.0)), s(1.0, OPEN)], fps, p) == ["right_click"], fps


def test_mouse_never_lands_on_screen_corner():
    from vision import Mouse
    size = (1920, 1080)
    m = config.CORNER_MARGIN_PX
    for corner in ((0, 0), (0, 1079), (1919, 0), (1919, 1079), (1, 1), (1918, 1078)):
        x, y = Mouse.off_corner(corner, size)
        assert min(x, 1919 - x) >= m or min(y, 1079 - y) >= m, (corner, x, y)
    # Các mép vẫn tới được (taskbar, nút Start)
    assert Mouse.off_corner((0, 540), size) == (0, 540)
    assert Mouse.off_corner((960, 1079), size) == (960, 1079)
    assert Mouse.off_corner((500, 300), size) == (500, 300)
    mouse = Mouse(dry_run=True)
    mouse.move(0, 0)
    mouse.move(1919, 1079)
    assert mouse.log == [("move", m, 0), ("move", 1919 - m, 1079)], mouse.log


def test_too_short_or_too_long_wink_ignored():
    evs, _, _ = run([s(0.5, OPEN), s(0.1, LW), s(1.0, OPEN)])
    assert evs == []
    evs, _, _ = run([s(0.5, OPEN), s(0.9, LW), s(1.0, OPEN)])
    assert evs == []


def test_scroll_direction_and_hold():
    mouth = (0.3, 0.3, 0.9)
    evs, _, _ = run([s(0.2, OPEN), s(0.2, mouth + (0.5,)), s(0.5, OPEN)])
    assert evs == []                                              # chưa giữ đủ 0.3 s
    evs, _, _ = run([s(0.2, OPEN), s(1.0, mouth + (0.5,)), s(0.5, OPEN)])
    assert evs and all(e.startswith("scroll:-") for e in names(evs))   # cúi xuống: cuộn xuống
    evs, _, _ = run([s(0.2, OPEN), s(1.0, mouth + (-0.5,)), s(0.5, OPEN)])
    assert evs and all(e.startswith("scroll:+") for e in names(evs))


def test_freeze_during_and_after_wink():
    _, frz, _ = run([s(0.5, OPEN), s(0.4, LW), s(0.6, OPEN)])
    n_open_before = int(0.5 / DT)
    assert not any(frz[:n_open_before])
    assert all(frz[n_open_before + 1: n_open_before + 12])        # đang nháy
    assert not frz[-1]                                            # đã trả lại điều khiển


def test_double_click_disabled_gives_immediate_click():
    old = config.DOUBLE_CLICK_ENABLED
    config.DOUBLE_CLICK_ENABLED = False
    try:
        evs, _, _ = run([s(0.5, OPEN), s(0.4, LW), s(0.3, OPEN)])
        assert names(evs) == ["left_click"] and evs[0][0] < 1.0
    finally:
        config.DOUBLE_CLICK_ENABLED = old


# ---------- CSDL ----------
def test_db_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.db")
        db.init(path)
        assert db.get_profile("x", path) is None
        p = dict(config.DEFAULTS); p["sensitivity"] = 2.0
        db.save_profile("x", p, path)
        p["sensitivity"] = 2.5
        db.save_profile("x", p, path)                             # ghi đè cùng tên
        assert db.get_profile("x", path)["sensitivity"] == 2.5
        assert len(db.list_profiles(path)) == 1


# ---------- Flask + luồng xử lý (khung hình giả, không camera) ----------
class _L:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


class _R:
    def __init__(self, px):
        self.multi_face_landmarks = [type("F", (), {"landmark": [_L(a / W, b / H, z / W) for a, b, z in px]})()]


def _frame_run(worker, steps):
    import vision  # noqa: F401
    frame0 = np.zeros((H, W, 3), np.uint8)
    t = 0.0
    for n, kw in steps:
        for _ in range(n):
            worker._process(frame0.copy(), _R(face_px(**kw)), t)
            t += DT
    return t


def test_worker_pipeline_move_and_click():
    from vision import VisionWorker
    w = VisionWorker(dry_run=True)
    w.set_active(True)
    _frame_run(w, [(40, {})])
    moves = [m for m in w.mouse.log if m[0] == "move"]
    assert moves, w.st
    assert abs(moves[-1][1] - 960) < 80 and abs(moves[-1][2] - 540) < 80, moves[-1]
    _frame_run(w, [(15, dict(left_closed=True)), (40, {})])
    clicks = [m[0] for m in w.mouse.log if m[0] != "move"]
    assert clicks == ["left_click"], (clicks, w.st)
    w2 = VisionWorker(dry_run=True)
    w2.set_active(True)
    _frame_run(w2, [(20, {}), (15, dict(right_closed=True)), (40, {})])
    assert [m[0] for m in w2.mouse.log if m[0] != "move"] == ["right_click"]


def test_calibration_updates_params():
    import time
    from vision import VisionWorker
    w = VisionWorker(dry_run=True)
    w.start_calibration()
    w._calib["t0"] = 0.0
    t, frame0 = 0.0, np.zeros((H, W, 3), np.uint8)
    seq = [(3.0, {}), (2.0, {}), (2.0, dict(left_closed=True, right_closed=True)), (3.2, dict(mouth_open=True))]
    for dur, kw in seq:
        for _ in range(int(dur / DT)):
            w._process(frame0.copy(), _R(face_px(**kw)), t)
            t += DT
    assert w._calib is None, w._calib_msg
    p = w.get_params()
    assert abs(p["ear_threshold"] - 0.65 * 0.4) < 0.03, p
    assert p["mar_threshold"] != config.DEFAULTS["mar_threshold"] and "tau_MAR" in w._calib_msg, w._calib_msg


def test_flask_endpoints():
    from app import create_app
    from vision import VisionWorker
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.db")
        db.init(path)
        w = VisionWorker(dry_run=True)
        c = create_app(w, path).test_client()
        assert b"/video_feed" in c.get("/").data
        s = c.get("/api/status").get_json()
        assert {"fps", "ear_l", "ear_r", "mar", "active", "gesture", "params", "calib"} <= set(s)
        assert c.post("/api/toggle", json={"active": True}).get_json()["active"] is True
        assert c.post("/api/config", json={"sensitivity": 2.0, "ear_th": 0.18}).get_json()["params"]["ear_threshold"] == 0.18
        assert c.post("/api/profiles", json={"name": "a"}).get_json()["ok"]
        assert c.post("/api/profiles", json={}).status_code == 400
        assert c.get("/api/profiles").get_json()[0]["sensitivity"] == 2.0
        assert c.post("/api/calibrate").get_json()["ok"]
        assert c.get("/api/status").get_json()["calib"]["running"] is True


def test_head_vec_zero_and_negative_denom():
    p_zero = dict(config.DEFAULTS, yaw_max=0.0, pitch_max=0.0)
    hx, hy = G.head_vec(5.0, -3.0, p_zero)
    assert np.isfinite(hx) and np.isfinite(hy)
    p_neg = dict(config.DEFAULTS, yaw_max=-18.0, pitch_max=14.0)
    hx_n, hy_n = G.head_vec(9.0, 7.0, p_neg)
    assert abs(hx_n - (-0.5)) < 1e-9 and abs(hy_n - 0.5) < 1e-9


def test_one_euro_edge_inputs():
    f = OneEuro(mincutoff=0.0, beta=0.0, dcutoff=0.0)
    assert f.filter(100.0, 0.0) == 100.0
    assert f.filter(120.0, 0.0) == 120.0  # te <= 0 không chia cho 0
    v = f.filter(150.0, 0.033)
    assert np.isfinite(v)


def test_no_face_stops_mouse_and_resets():
    from vision import VisionWorker
    w = VisionWorker(dry_run=True)
    w.set_active(True)
    _frame_run(w, [(10, {})])
    n_before = len(w.mouse.log)
    assert n_before > 0 and w._last_c is not None
    empty_res = type("E", (), {"multi_face_landmarks": []})()
    frame0 = np.zeros((H, W, 3), np.uint8)
    w._process(frame0, empty_res, 1.0)
    assert w.st["face"] is False and w.st["gesture"] == "no_face"
    assert len(w.mouse.log) == n_before
    assert w._last_c is not None  # mất 1 frame chưa reset _last_c
    for k in range(2, 6):
        w._process(frame0, empty_res, 1.0 + k * DT)
    assert w._last_c is None       # mất >= 5 frame mới reset bộ lọc & _last_c
    assert len(w.mouse.log) == n_before


def test_calibration_warns_when_eyes_not_closed():
    from vision import VisionWorker
    w = VisionWorker(dry_run=True)
    w.start_calibration()
    w._calib["t0"] = 0.0
    t, frame0 = 0.0, np.zeros((H, W, 3), np.uint8)
    seq = [(3.0, {}), (2.0, {}), (2.0, {}), (3.2, dict(mouth_open=True))]  # bước 2b không nhắm mắt
    for dur, kw in seq:
        for _ in range(int(dur / DT)):
            w._process(frame0.copy(), _R(face_px(**kw)), t)
            t += DT
    assert w._calib is None
    assert "Cảnh báo" in w._calib_msg
    assert abs(w.get_params()["ear_threshold"] - 0.65 * 0.4) < 0.03


def test_evaluate_gestures_classify():
    from tools.evaluate_gestures import GESTURE_SPECS, _classify
    m_left = dict((k, m) for k, _, m, _ in GESTURE_SPECS)["left_click"]
    assert _classify(["left_click"], m_left)[0] == "tp"
    assert _classify(["right_click"], m_left)[0] == "fp"
    assert _classify([], m_left)[0] == "fn"
    assert _classify([], None)[0] == "tp"
    assert _classify(["left_click"], None)[0] == "fp"


def test_wink_tolerates_slight_other_eye_squint():
    p = dict(ear_threshold=0.22, mar_threshold=0.55, dwell_time=0.18)
    # Bắt đầu nháy mắt trái rõ, giữa nhịp mắt phải nheo nhẹ xuống dưới tau+0.02 và chạm tau-0.015 (chênh lệch vẫn >= 0.04)
    evs, _, _ = run([
        s(0.3, (0.30, 0.30, 0.1, 0.0)),
        s(0.15, (0.14, 0.25, 0.1, 0.0)),
        s(0.15, (0.14, 0.23, 0.1, 0.0)),    # dưới tau + 0.02
        s(0.10, (0.14, 0.205, 0.1, 0.0)),   # dưới tau (tau - 0.015) nhưng diff = 0.065 >= 0.04
        s(0.8, (0.30, 0.30, 0.1, 0.0)),
    ], params=p)
    assert names(evs) == ["left_click"], evs
    # Hai mắt cùng nhắm lệch nhau ít (< WINK_DIFF_MIN): coi là chớp mắt tự nhiên, không click
    evs2, _, _ = run([
        s(0.3, (0.30, 0.30, 0.1, 0.0)),
        s(0.3, (0.14, 0.15, 0.1, 0.0)),
        s(0.8, (0.30, 0.30, 0.1, 0.0)),
    ], params=p)
    assert evs2 == [], evs2


def test_calibration_adapts_tau_ear_for_glasses_or_small_eyes():
    from vision import VisionWorker

    def _px_with_ear(target_ear, mouth_open=False):
        px = face_px(mouth_open=mouth_open)
        hgt = 15.0 * target_ear
        offs = [(0, 0), (10, -hgt), (20, -hgt), (30, 0), (20, hgt), (10, hgt)]
        for idx, p1 in ((G.EYE_MP_RIGHT, px[33, :2].copy()), (G.EYE_MP_LEFT, px[263, :2].copy() - np.array([30.0, 0.0]))):
            for i, (dx, dy) in zip(idx, offs):
                px[i, :2] = (p1[0] + dx, p1[1] + dy)
        return px

    w = VisionWorker(dry_run=True)
    w.start_calibration()
    w._calib["t0"] = 0.0
    t, frame0 = 0.0, np.zeros((H, W, 3), np.uint8)
    # EAR_open=0.28, EAR_closed=0.20 -> 0.65 * 0.28 = 0.182 < 0.20 -> phải tự nâng tau_EAR vào (0.20, 0.28)
    seq = [(3.0, 0.28, False), (2.0, 0.28, False), (2.0, 0.20, False), (3.2, 0.28, True)]
    for dur, ear_v, mo in seq:
        for _ in range(int(dur / DT)):
            w._process(frame0.copy(), _R(_px_with_ear(ear_v, mo)), t)
            t += DT
    assert w._calib is None
    tau = w.get_params()["ear_threshold"]
    assert 0.20 < tau < 0.28, (tau, w._calib_msg)
    assert "EAR_closed=" in w._calib_msg and "đã tự chỉnh" in w._calib_msg, w._calib_msg


def test_db_defaults_match_config():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "defaults.db")
        db.init(path)
        with db._conn(path) as c:
            c.execute("INSERT INTO user_profiles (profile_name) VALUES ('d')")
        c.close()
        got = db.get_profile("d", path)
        for k, v in config.DEFAULTS.items():
            assert abs(got[k] - float(v)) < 1e-9, (k, got[k], v)


def test_asymmetric_eyes_no_false_freeze_and_clicks():
    p = dict(ear_threshold=0.18, ear_threshold_l=0.14, ear_threshold_r=0.19, mar_threshold=0.55, dwell_time=0.18)
    # Mắt mở không đều (0.19, 0.25): không bị freeze
    _, frz, _ = run([s(0.4, (0.19, 0.25, 0.1, 0.0))], params=p)
    assert not any(frz), frz
    # Nháy trái (0.11, 0.25) -> left_click
    evs_l, _, _ = run([
        s(0.3, (0.19, 0.25, 0.1, 0.0)),
        s(0.3, (0.11, 0.25, 0.1, 0.0)),
        s(0.8, (0.19, 0.25, 0.1, 0.0)),
    ], params=p)
    assert names(evs_l) == ["left_click"], evs_l
    # Nháy phải (0.19, 0.14) -> right_click
    evs_r, _, _ = run([
        s(0.3, (0.19, 0.25, 0.1, 0.0)),
        s(0.3, (0.19, 0.14, 0.1, 0.0)),
        s(0.8, (0.19, 0.25, 0.1, 0.0)),
    ], params=p)
    assert names(evs_r) == ["right_click"], evs_r
    # Chớp cả 2 mắt (0.11, 0.14) -> bỏ qua
    evs_b, _, _ = run([
        s(0.3, (0.19, 0.25, 0.1, 0.0)),
        s(0.3, (0.11, 0.14, 0.1, 0.0)),
        s(0.8, (0.19, 0.25, 0.1, 0.0)),
    ], params=p)
    assert evs_b == [], evs_b


def test_calibration_computes_per_eye_thresholds_for_asymmetric_eyes():
    from vision import VisionWorker

    def _px_asym(ear_l_t, ear_r_t, mouth_open=False):
        px = face_px(mouth_open=mouth_open)
        for idx, p1, target_ear in (
            (G.EYE_MP_RIGHT, px[33, :2].copy(), ear_l_t),
            (G.EYE_MP_LEFT, px[263, :2].copy() - np.array([30.0, 0.0]), ear_r_t),
        ):
            hgt = 15.0 * target_ear
            offs = [(0, 0), (10, -hgt), (20, -hgt), (30, 0), (20, hgt), (10, hgt)]
            for i, (dx, dy) in zip(idx, offs):
                px[i, :2] = (p1[0] + dx, p1[1] + dy)
        return px

    w = VisionWorker(dry_run=True)
    w.start_calibration()
    w._calib["t0"] = 0.0
    t, frame0 = 0.0, np.zeros((H, W, 3), np.uint8)
    seq = [(3.0, 0.19, 0.25, False), (2.0, 0.19, 0.25, False), (2.0, 0.11, 0.14, False), (3.2, 0.19, 0.25, True)]
    for dur, el, er, mo in seq:
        for _ in range(int(dur / DT)):
            w._process(frame0.copy(), _R(_px_asym(el, er, mo)), t)
            t += DT
    assert w._calib is None
    st = w.get_status()
    assert st["ear_threshold_l"] < st["ear_threshold_r"], st
    assert st["ear_threshold_l"] < 0.19 and st["ear_threshold_r"] < 0.25, st
    w.set_active(True)
    w._process(frame0.copy(), _R(_px_asym(0.19, 0.25)), t)
    moves = [m for m in w.mouse.log if m[0] == "move"]
    assert moves, "Mắt mở (0.19, 0.25) không được bị freeze"


def test_mouse_skips_duplicate_move():
    from vision import Mouse
    m = Mouse(dry_run=True)
    m.move(500.2, 400.1)
    m.move(500.2, 400.1)
    m.move(501.0, 400.1)
    assert len(m.log) == 2 and m.log == [("move", 500, 400), ("move", 501, 400)], m.log


def test_gaze_normalizes_both_axes_and_weights_wider_eye():
    px = face_px()
    # Dịch tâm mống mắt cả hai mắt xuống +3.6 px trong hốc mắt cao 12 px (half_h=6) -> gy = 0.6 > 0.5 (với GAZE_GAIN=1.0)
    for _, _, _, _, iris in G.GAZE_EYES:
        px[iris, 1] += 3.6
    _, gy = G.gaze(px)
    assert abs(gy) > 0.5, gy
    # Mắt trái (GAZE_EYES[0], iris 468) bị lệch ngang +6 px và nheo (0.10), mắt phải (473) nhìn thẳng (0.30)
    px2 = face_px()
    px2[G.GAZE_EYES[0][4], 0] += 6.0
    gx_eq, _ = G.gaze(px2, ear_weights=(0.30, 0.30))
    gx_wt, _ = G.gaze(px2, ear_weights=(0.10, 0.30))
    assert abs(gx_wt) < 0.5 * abs(gx_eq), (gx_eq, gx_wt)


def test_calibration_zeros_neutral_gaze():
    from vision import VisionWorker

    def _px_gaze_down(dy=2.0, mouth_open=False):
        px = face_px(mouth_open=mouth_open)
        for _, _, _, _, iris in G.GAZE_EYES:
            px[iris, 1] += dy
        return px

    w = VisionWorker(dry_run=True)
    w.start_calibration()
    w._calib["t0"] = 0.0
    t, frame0 = 0.0, np.zeros((H, W, 3), np.uint8)
    seq = [(3.0, False), (2.0, False), (2.0, False), (3.2, True)]
    for dur, mo in seq:
        for _ in range(int(dur / DT)):
            w._process(frame0.copy(), _R(_px_gaze_down(2.0, mo)), t)
            t += DT
    assert w._calib is None
    assert w._gaze_neutral[1] > 0.2, w._gaze_neutral
    w.set_active(True)
    for k in range(10):
        w._process(frame0.copy(), _R(_px_gaze_down(2.0)), t + k * DT)
    moves = [m for m in w.mouse.log if m[0] == "move"]
    assert moves and abs(moves[-1][2] - 540) < 60, moves[-1]


def test_mouse_lerp_step_and_hold():
    from vision import Mouse
    cur = Mouse._lerp_step(None, (100.0, 50.0), 0.35)
    assert cur == (100.0, 50.0)
    nxt = Mouse._lerp_step((0.0, 0.0), (100.0, 50.0), 0.35)
    assert abs(nxt[0] - 35.0) < 1e-9 and abs(nxt[1] - 17.5) < 1e-9
    done = Mouse._lerp_step((99.7, 49.8), (100.0, 50.0), 0.35)
    assert done == (100.0, 50.0)
    m = Mouse(dry_run=True)
    m._cur = (200.0, 300.0)
    m._target = (500.0, 600.0)
    m.hold()
    assert m._target == (200.0, 300.0) and m._last_target == (200, 300)
    m.reset_motion()
    assert m._target is None and m._cur is None and m._last_pos is None and m._last_target is None


# ---------- tư thế đầu 50 điểm cứng + vùng chết mềm ----------
def _rigid_model3d():
    """Mô hình 3D tổng hợp cho RIGID_IDX: mặt cong, đầu mũi ở gốc và gần camera nhất."""
    rng = np.random.default_rng(7)
    pts = []
    for i in G.RIGID_IDX:
        if i == 1:
            pts.append((0.0, 0.0, 0.0))
            continue
        x, y = rng.uniform(-70, 70), rng.uniform(-90, 40)
        pts.append((x, y, 25.0 + 0.006 * x * x + 0.003 * y * y))
    return np.array(pts)


RIGID3D = _rigid_model3d()


def face_px_full(yaw=0.0, pitch=0.0, noise=0.0, rng=None, **kw):
    """face_px() + 50 điểm cứng chiếu từ RIGID3D (có cả z theo thang pixel như MediaPipe)."""
    px = face_px(yaw, pitch, **kw)
    a, b = np.radians(yaw), np.radians(pitch)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    p3 = (rx @ ry @ RIGID3D.T).T + np.array([0, 0, 600.0])
    f = float(W)
    px[G.RIGID_IDX, 0] = f * p3[:, 0] / p3[:, 2] + W / 2
    px[G.RIGID_IDX, 1] = f * p3[:, 1] / p3[:, 2] + H / 2
    px[G.RIGID_IDX, 2] = (p3[:, 2] - 600.0) * f / 600.0
    if noise > 0:
        px[G.RIGID_IDX, :2] += rng.normal(0, noise, (len(G.RIGID_IDX), 2))
    return px


def test_rigid_pose_signs_and_scale():
    m = G.build_head_model([face_px_full()])
    assert m is not None and m.shape == (len(G.RIGID_IDX), 3)
    for yaw in (-15, 12):
        img = project(G.MODEL_3D, yaw_deg=yaw)
        nose_dx = img[0, 0] - (img[2, 0] + img[3, 0]) / 2
        gy, gp = G.head_pose_rigid(face_px_full(yaw=yaw), W, H, m)
        assert np.sign(gy) == np.sign(nose_dx), (yaw, gy)               # cùng quy ước dấu với head_pose()
        assert abs(abs(gy) - config.RIGID_POSE_SCALE * abs(yaw)) < 0.2 * config.RIGID_POSE_SCALE * abs(yaw), (yaw, gy)
        assert abs(gp) < 2.0, gp
    for pitch in (-10, 8):
        gy, gp = G.head_pose_rigid(face_px_full(pitch=pitch), W, H, m)
        gy6, gp6 = G.head_pose(face_px_full(pitch=pitch), W, H)
        assert np.sign(gp) == np.sign(gp6), (pitch, gp, gp6)
        assert abs(gy) < 2.0, gy


def test_build_head_model_rejects_degenerate():
    assert G.build_head_model([face_px()]) is None                      # ảnh tổng hợp 6 điểm: các điểm cứng trùng nhau
    assert G.head_pose_rigid(face_px_full(), W, H, None) is None


def test_soft_deadzone_still_and_continuous():
    from filters import SoftDeadzone2D
    s = SoftDeadzone2D(0.02, 0.04)
    assert s.update(0.0, 0.0) == (0.0, 0.0)
    rng = np.random.default_rng(1)
    for _ in range(200):                                                 # dao động trong elip: đứng yên tuyệt đối
        assert s.update(rng.uniform(-0.013, 0.013), rng.uniform(-0.027, 0.027)) == (0.0, 0.0)
    a = s.update(0.10, 0.0)                                              # ra ngoài: chỉ đi phần vượt, không nhảy bậc
    assert abs(a[0] - 0.08) < 1e-9 and a[1] == 0.0
    prev = a[0]
    for k in range(1, 20):                                               # di chuyển đều: điểm neo trượt đều theo
        a = s.update(0.10 + 0.005 * k, 0.0)
        assert abs((a[0] - prev) - 0.005) < 1e-9
        prev = a[0]


def test_soft_deadzone_sticky_lock_no_jump():
    from filters import SoftDeadzone2D
    s = SoftDeadzone2D(0.02, 0.02, lock_after_s=0.35, lock_gain=2.0, unlock_s=0.2)
    t = 0.0
    for _ in range(15):                                                  # đứng yên 0.5 s -> khóa dừng
        s.update(0.0, 0.0, t)
        t += DT
    assert s.scale == 2.0
    assert s.update(0.035, 0.0, t) == (0.0, 0.0)                         # lệch 0.035 (> 1x, < 2x): vẫn ghim chặt
    t += DT
    prev, steps = 0.0, []
    for k in range(1, 30):                                               # bắt đầu đi đều: không có cú nhảy lớn
        a = s.update(0.035 + 0.006 * k, 0.0, t)
        t += DT
        steps.append(a[0] - prev)
        prev = a[0]
    assert s.scale == 1.0                                                # đã thu bán kính về 1x
    assert max(steps) < 0.006 + 0.04 * DT / 0.2 + 1e-9, max(steps)      # bước tối đa = tốc độ đi + tốc độ thu bán kính


def _rigid_worker():
    from vision import VisionWorker
    old = config.HEAD_POSE_METHOD
    config.HEAD_POSE_METHOD = "rigid"
    w = VisionWorker(dry_run=True)
    w.set_active(True)
    return w, old


def _run_full(w, n, t0, rng, noise=0.5, yaw_fn=lambda k: 0.0):
    frame0 = np.zeros((H, W, 3), np.uint8)
    t = t0
    for k in range(n):
        w._process(frame0.copy(), _R(face_px_full(yaw=yaw_fn(k), noise=noise, rng=rng)), t)
        t += DT
    return t


def test_rigid_pipeline_still_head_does_not_jitter():
    w, old = _rigid_worker()
    try:
        rng = np.random.default_rng(3)
        t = _run_full(w, 45, 0.0, rng)                                   # 15 khung dựng mô hình + ổn định bộ lọc
        assert w._head_model is not None
        n0 = len(w.mouse.log)
        _run_full(w, 150, t, rng)                                        # 5 s giữ yên, nhiễu điểm mốc 0.5 px
        moves = [m for m in w.mouse.log[n0:] if m[0] == "move"]
        assert len(moves) <= 2, moves                                    # (cũ: con trỏ đổi chỗ gần như mọi khung)
    finally:
        config.HEAD_POSE_METHOD = old


def test_rigid_pipeline_follows_head_turn():
    w, old = _rigid_worker()
    try:
        rng = np.random.default_rng(4)
        t = _run_full(w, 45, 0.0, rng)
        x0 = [m for m in w.mouse.log if m[0] == "move"][-1][1]
        # project(): yaw âm = mũi sang PHẢI ảnh -> con trỏ phải sang phải. Quay 8 độ trong 0.4 s, dừng 0.1 s.
        _run_full(w, 15, t, rng, yaw_fn=lambda k: -8.0 * min(1.0, (k + 1) / 12.0))
        x1 = [m for m in w.mouse.log if m[0] == "move"][-1][1]
        ideal = 0.5 * config.DEFAULTS["sensitivity"] * 1920 * 8.0 * config.RIGID_POSE_SCALE / config.DEFAULTS["yaw_max"]
        assert x1 - x0 > 0.6 * min(ideal, 1919 - x0), (x0, x1, ideal)   # sau 0.5 s đã đi được > 60% quãng đường
    finally:
        config.HEAD_POSE_METHOD = old


def test_calibration_builds_and_saves_head_model():
    from vision import VisionWorker
    old = config.HEAD_POSE_METHOD
    config.HEAD_POSE_METHOD = "rigid"
    try:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "hm.npy")
            w = VisionWorker(dry_run=True, head_model_path=path)
            w.start_calibration()
            w._calib["t0"] = 0.0
            t, frame0 = 0.0, np.zeros((H, W, 3), np.uint8)
            seq = [(3.0, dict(yaw=4.0)), (2.0, dict(yaw=4.0)), (2.0, dict(yaw=4.0, left_closed=True, right_closed=True)),
                   (3.2, dict(yaw=4.0, mouth_open=True))]
            for dur, kw in seq:
                for _ in range(int(dur / DT)):
                    w._process(frame0.copy(), _R(face_px_full(**kw)), t)
                    t += DT
            assert w._calib is None and "mô hình đầu" in w._calib_msg, w._calib_msg
            assert os.path.exists(path)
            w.set_active(True)                                             # giữ đúng tư thế lúc hiệu chỉnh -> con trỏ ở giữa
            for _ in range(20):
                w._process(frame0.copy(), _R(face_px_full(yaw=4.0)), t)
                t += DT
            mv = [m for m in w.mouse.log if m[0] == "move"][-1]
            assert abs(mv[1] - 960) < 10 and abs(mv[2] - 540) < 10, mv
            w2 = VisionWorker(dry_run=True, head_model_path=path)          # khởi động lại: nạp đúng mô hình đã lưu
            assert w2._head_model is not None and np.allclose(w2._head_model, w._head_model)
    finally:
        config.HEAD_POSE_METHOD = old


def test_hands_free_resume_from_paused_state():
    from vision import VisionWorker
    w = VisionWorker(dry_run=True)
    assert w.active is False
    frame0 = np.zeros((H, W, 3), np.uint8)
    t = 0.0
    closed = dict(left_closed=True, right_closed=True)

    def feed(dur, **kw):
        nonlocal t
        for _ in range(int(round(dur / DT))):
            w._process(frame0.copy(), _R(face_px(**kw)), t)
            t += DT

    # Chỉ há miệng 2 s khi đang tạm dừng -> vẫn tạm dừng
    feed(2.0, mouth_open=True)
    assert w.active is False, "Chỉ há miệng không được tự bật lại"
    feed(0.3)
    # Nhắm 2 mắt trước 0.4 s rồi há miệng giữ 1.2 s -> tự bật active=True
    feed(0.4, **closed)
    feed(1.2, mouth_open=True, **closed)
    assert w.active is True, "Nhắm mắt rồi há miệng 1 s phải tự tiếp tục từ paused"
    # Giữ nguyên cử chỉ thêm 1.5 s -> KHÔNG bị tắt ngược lại
    feed(1.5, mouth_open=True, **closed)
    assert w.active is True, "Giữ tiếp cử chỉ không được tắt ngược lại"
    # Thả ra, làm lại cử chỉ -> tự tạm dừng về active=False
    feed(0.3)
    feed(0.4, **closed)
    feed(1.2, mouth_open=True, **closed)
    assert w.active is False, "Nhắm mắt rồi há miệng 1 s phải tự tạm dừng"
    # Giữ tiếp -> không bật lại ngay
    feed(1.5, mouth_open=True, **closed)
    assert w.active is False, "Giữ tiếp cử chỉ không được bật lại ngay"


def test_profile_save_and_load_all_params():
    from app import create_app
    from vision import VisionWorker
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "profiles.db")
        w = VisionWorker(dry_run=True)
        c = create_app(w, path).test_client()   # tự khởi tạo bảng user_profiles nếu chưa có
        saved = {
            "sensitivity": 1.85,
            "smoothing_factor": 0.62,
            "ear_threshold": 0.215,
            "dwell_time": 0.16,
            "mar_threshold": 0.48,
        }
        assert c.post("/api/config", json=saved).get_json()["ok"]
        r = c.post("/api/profiles", json={"name": "ngoc"}).get_json()
        assert r["ok"] is True and r["name"] == "ngoc", r
        # Đổi sang giá trị khác rồi nạp lại hồ sơ "ngoc"
        c.post("/api/config", json={"sensitivity": 0.7, "smoothing_factor": 0.1,
                                    "ear_threshold": 0.12, "dwell_time": 0.35, "mar_threshold": 0.8})
        items = c.get("/api/profiles").get_json()
        assert len(items) == 1 and items[0]["profile_name"] == "ngoc"
        loaded = c.post("/api/config", json=items[0]).get_json()["params"]
        for k, v in saved.items():
            assert abs(loaded[k] - v) < 1e-9, (k, loaded[k], v)


def test_scroll_blocks_pause_until_mouth_closes_and_tracks_progress():
    # Kiểu tạm dừng cũ bằng há miệng: chỉ còn chạy khi bật lại MOUTH_PAUSE_ENABLED
    old = config.MOUTH_PAUSE_ENABLED
    config.MOUTH_PAUSE_ENABLED = True
    try:
        _scroll_blocks_mouth_pause()
    finally:
        config.MOUTH_PAUSE_ENABLED = old


def _scroll_blocks_mouth_pause():
    e = GestureEngine()
    t = 0.0
    evs = []
    # Mở miệng + cúi đầu để cuộn -> khóa pause trong suốt lần há miệng này
    for _ in range(int(round(0.6 / DT))):
        ev, _, _ = e.update(t, 0.3, 0.3, 0.9, 0.5, P)
        evs += ev
        t += DT
    assert e.has_scrolled_in_mouth_open is True
    # Đưa đầu thẳng nhưng CHƯA ngậm miệng suốt 2.0 s -> KHÔNG được pause
    for _ in range(int(round(2.0 / DT))):
        ev, _, _ = e.update(t, 0.3, 0.3, 0.9, 0.0, P)
        evs += ev
        t += DT
    assert "pause" not in evs and e.pause_progress == 0.0, (evs, e.pause_progress)
    # Ngậm miệng -> reset cờ has_scrolled_in_mouth_open
    e.update(t, 0.3, 0.3, 0.1, 0.0, P)
    t += DT
    assert e.has_scrolled_in_mouth_open is False
    # Há miệng giữ thẳng 0.75 s -> pause_progress ở khoảng giữa (0.3..0.8)
    for _ in range(int(round(0.75 / DT))):
        e.update(t, 0.3, 0.3, 0.9, 0.0, P)
        t += DT
    assert 0.3 < e.pause_progress < 0.8, e.pause_progress
    # Giữ tiếp thêm 1.0 s (tổng ~1.75 s) -> phát đúng 1 pause và reset progress
    evs2 = []
    for _ in range(int(round(1.0 / DT))):
        ev, _, _ = e.update(t, 0.3, 0.3, 0.9, 0.0, P)
        evs2 += ev
        t += DT
    assert evs2 == ["pause"] and e.pause_progress == 0.0, (evs2, e.pause_progress)


def test_profile_delete_endpoint_and_protect_default():
    from app import create_app
    from vision import VisionWorker
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "del.db")
        w = VisionWorker(dry_run=True)
        c = create_app(w, path).test_client()
        assert c.post("/api/profiles", json={"name": "default"}).get_json()["ok"]
        assert c.post("/api/profiles", json={"name": "ngoc"}).get_json()["ok"]
        # Không cho phép xóa default
        assert c.post("/api/profiles/delete", json={"name": "default"}).status_code == 400
        # Xóa thành công ngoc
        r = c.post("/api/profiles/delete", json={"name": "ngoc"})
        assert r.status_code == 200 and r.get_json()["ok"] is True
        names_left = [p["profile_name"] for p in c.get("/api/profiles").get_json()]
        assert names_left == ["default"], names_left
        # Xóa lại không tồn tại (DELETE) -> 404
        assert c.delete("/api/profiles/delete?name=ngoc").status_code == 404



def _trap(t, t0, a, h, r):
    if t < t0 or t > t0 + a + h + r:
        return 0.0
    if t < t0 + a:
        return (t - t0) / a
    if t < t0 + a + h:
        return 1.0
    return 1.0 - (t - t0 - a - h) / r


def test_small_or_uneven_eyes_get_own_thresholds():
    """Mắt trái 0.27, mắt phải nhỏ / sau kính 0.19, hồ sơ chỉ có ngưỡng chung (như khi mở lại app)."""
    from filters import LastSavgol
    from vision import VisionWorker
    ol, orr = 0.27, 0.19
    p = dict(ear_threshold=0.65 * (ol + orr) / 2, mar_threshold=0.55, dwell_time=0.13)

    def winks(t):                                       # 5 lần nháy trái (4-14 s) rồi 5 lần nháy phải (14-24 s)
        g = _trap(t % 2, 0.8, 0.06, 0.25, 0.06)
        if t < 14:
            return ol - (ol - 0.06) * g, orr * (1 - 0.2 * g)
        return ol * (1 - 0.2 * g), orr - (orr - 0.05) * g
    scenes = {
        "nhìn xuống": (lambda t: (ol * (1 - 0.15 * _trap(t % 3, 1, 0.15, 0.6, 0.15)),
                                  orr * (1 - 0.15 * _trap(t % 3, 1, 0.15, 0.6, 0.15))), 30, []),
        "chớp lệch": (lambda t: (ol - (ol - 0.06) * _trap(t % 4, 2.0, 0.08, 0.08, 0.10),
                                 orr - (orr - 0.05) * _trap(t % 4, 1.95, 0.08, 0.18, 0.10)), 30, []),
        "kính lóa": (lambda t: (ol, orr * (1 - 0.25 * _trap(t % 5, 2, 0.05, 0.3, 0.05))), 30, []),
        "nháy thật": (winks, 24, ["left_click"] * 5 + ["right_click"] * 5),
    }
    for fps in (30, 15):
        for name, (fn, dur, want) in scenes.items():
            w, e = VisionWorker(dry_run=True), GestureEngine()
            sl, sr, rng = LastSavgol(), LastSavgol(), np.random.default_rng(0)
            evs = []
            for k in range(int(dur * fps)):
                t = k / fps
                el, er = fn(t)
                el, er = sl.push(el + rng.normal(0, 0.01)), sr.push(er + rng.normal(0, 0.01))
                w._update_ear_ratio(t, el, er)
                tl, tr = w._eye_thresholds(p)
                ev, _, _ = e.update(t, el, er, 0.1, 0.0, dict(p, ear_threshold_l=tl, ear_threshold_r=tr))
                evs += [x for x in ev if x.endswith("click")] if t >= 4 else []
            assert evs == want, (fps, name, evs)
            tl, tr = w._eye_thresholds(p)
            assert tl > tr, (fps, name, tl, tr)            # mắt nhỏ hơn có ngưỡng thấp hơn


def _gate_run(yaw_fn, pitch_fn, dur, seed=0, noise=0.35):
    """Chạy 1€ (như app) + MotionGate trên góc đầu (độ). Trả về mảng (t, yaw_ra, pitch_ra)."""
    from filters import MotionGate, OneEuro
    rng = np.random.default_rng(seed)
    mc = config.pose_mincutoff(0.55)
    fy = OneEuro(mc, config.POSE_ONE_EURO_BETA, config.POSE_ONE_EURO_DCUTOFF)
    fp = OneEuro(mc, config.POSE_ONE_EURO_BETA, config.POSE_ONE_EURO_DCUTOFF)
    g = MotionGate(config.GATE_MOVE_DEG, config.GATE_MOVE_SPEED, config.GATE_STOP_SPEED,
                   config.GATE_STOP_S, config.GATE_WIN_S, config.GATE_OFFSET_TAU_S,
                   config.GATE_REARM_S, config.GATE_REARM_DEG, config.GATE_REARM_SPEED)
    out = []
    for k in range(int(dur / DT)):
        t = k * DT
        y = fy.filter(yaw_fn(t) + rng.normal(0, noise), t)
        q = fp.filter(pitch_fn(t) + rng.normal(0, noise), t)
        out.append((t,) + tuple(g.update(y, q, t)))
    return np.array(out)


def test_motion_gate_still_head_with_drift_does_not_move():
    # Ngồi yên: đầu tự trôi chậm ±0.7° (thở, tư thế) + nhiễu nhanh 0.35° như đo trên webcam thật
    for seed in range(3):
        o = _gate_run(lambda t: 0.7 * math.sin(2 * math.pi * t / 5.0), lambda t: 0.6 * math.sin(2 * math.pi * t / 4.0 + 1), 12.0, seed)
        o = o[o[:, 0] > 1.0]
        assert np.ptp(o[:, 1]) == 0.0 and np.ptp(o[:, 2]) == 0.0, (seed, np.ptp(o[:, 1]), np.ptp(o[:, 2]))


def test_motion_gate_follows_deliberate_move_without_drift_offset():
    def ramp(t, t0, amp, dur):
        s_ = min(max((t - t0) / dur, 0.0), 1.0)
        return amp * (10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5)
    # Quay đầu 1.5° trong 0.3 s: con trỏ đi được >= 85% quãng
    o = _gate_run(lambda t: ramp(t, 2.0, 1.5, 0.3), lambda t: 0.0, 4.0, noise=0.0)
    moved = o[-1, 1] - o[o[:, 0] < 2.0][-1, 1]
    assert moved >= 0.85 * 1.5, moved
    # Đầu trôi sang trái 1° lúc đang khóa, rồi ngẩng lên 2°: con trỏ đi lên, không bị kéo chéo sang trái
    o = _gate_run(lambda t: -min(t, 4.0) * 0.25, lambda t: ramp(t, 5.0, -2.0, 0.4), 6.5, noise=0.0)
    before = o[o[:, 0] < 5.0][-1]
    d = o[o[:, 0] < 5.6][-1] - before
    ang = math.degrees(math.atan2(abs(d[1]), abs(d[2])))
    assert d[2] < -1.5 and ang < 20.0, (d, ang)


def test_motion_gate_easier_follow_up_after_stop_but_still_locks():
    def ramp(t, t0, amp, dur):
        s_ = min(max((t - t0) / dur, 0.0), 1.0)
        return amp * (10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5)
    # Quay 4° rồi dừng 0.5 s, chỉnh tiếp 0.8° chậm (0.5 s): ngay sau khi dừng ngưỡng thấp hơn nên vẫn đi
    yaw = lambda t: ramp(t, 1.0, 4.0, 0.5) + ramp(t, 2.0, 0.8, 0.5)
    o = _gate_run(yaw, lambda t: 0.0, 4.0, noise=0.0)
    moved = o[-1, 1] - o[o[:, 0] < 2.0][-1, 1]
    assert moved >= 0.8 * 0.8, moved
    # Cùng cú chỉnh đó nhưng từ lúc đã ngồi yên lâu: vẫn giữ ngưỡng chặt, không đi
    o = _gate_run(lambda t: ramp(t, 3.0, 0.8, 0.5), lambda t: 0.0, 5.0, noise=0.0)
    assert np.ptp(o[o[:, 0] > 1.0][:, 1]) == 0.0
    # Quay xong rồi ngồi yên có trôi + nhiễu: khóa lại, không tự nhích
    for seed in range(3):
        o = _gate_run(lambda t: ramp(t, 1.0, 4.0, 0.5) + 0.3 * math.sin(2 * math.pi * t / 5.0), lambda t: 0.0, 8.0, seed)
        tail = o[o[:, 0] > 3.0]
        assert np.ptp(tail[:, 1]) < 0.3, (seed, np.ptp(tail[:, 1]))

def test_adaptive_accel_slow_fine_and_fast_normal():
    from vision import VisionWorker
    # Kiểm tra đường cong smoothstep
    f0 = VisionWorker.adaptive_accel_factor(0.0)
    fs = VisionWorker.adaptive_accel_factor(config.ACCEL_SLOW_SPEED)
    fm = VisionWorker.adaptive_accel_factor((config.ACCEL_SLOW_SPEED + config.ACCEL_FAST_SPEED) / 2.0)
    ff = VisionWorker.adaptive_accel_factor(config.ACCEL_FAST_SPEED)
    fh = VisionWorker.adaptive_accel_factor(config.ACCEL_FAST_SPEED + 22.0)
    assert abs(f0 - config.ACCEL_MIN_FACTOR) < 1e-9
    assert abs(fs - config.ACCEL_MIN_FACTOR) < 1e-9
    assert abs(fm - (config.ACCEL_MIN_FACTOR + 1.0) / 2.0) < 1e-9
    assert abs(ff - 1.0) < 1e-9 and abs(fh - 1.0) < 1e-9
    assert fs < fm < ff

    # Quay chậm gần ACCEL_SLOW_SPEED -> biên độ đầu ra giảm xuống ~ACCEL_MIN_FACTOR (0.35x)
    w = VisionWorker(dry_run=True)
    p = dict(config.DEFAULTS)
    y0, _ = w._apply_adaptive_accel(0.0, 0.0, 0.0, 0.0, p)
    for k in range(1, 31):
        y_slow, _ = w._apply_adaptive_accel(k * (1.5 * DT), 0.0, 1.5, DT, p)
    raw_slow = 30 * (1.5 * DT)
    assert abs((y_slow - y0) - raw_slow * config.ACCEL_MIN_FACTOR) < 1e-6, (y_slow, raw_slow)

    # Quay nhanh >= ACCEL_FAST_SPEED -> bám đủ biên độ, không bị kẹt neo khi đổi chiều
    for k in range(1, 21):
        y_fast, _ = w._apply_adaptive_accel(raw_slow + k * 0.5, 0.0, 25.0, DT, p)
    target = raw_slow + 20 * 0.5
    assert abs(y_fast - target) < 0.8, (y_fast, target)
    for k in range(1, 31):
        y_back, _ = w._apply_adaptive_accel(target - k * 0.4, 0.0, 25.0, DT, p)
    assert abs(y_back - (target - 30 * 0.4)) < 0.5, (y_back, target - 30 * 0.4)


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", name, "->", repr(e))
    sys.exit(1 if fails else 0)
