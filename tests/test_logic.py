"""Kiểm thử logic không cần camera. Chạy: python tests/test_logic.py  (hoặc pytest)."""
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
    assert evs[0][0] >= 0.5 + 0.4 + config.DOUBLE_GAP_S - 0.1     # click đơn chờ hết thời gian nháy đúp


def test_double_click():
    evs, _, _ = run([s(0.5, OPEN), s(0.4, LW), s(0.2, OPEN), s(0.4, LW), s(1.0, OPEN)])
    assert names(evs) == ["double_click"]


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


def test_pause_on_two_seconds_closed():
    evs, _, _ = run([s(0.5, OPEN), s(2.3, BOTH), s(0.5, OPEN)])
    assert names(evs) == ["pause"]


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
        self.multi_face_landmarks = [type("F", (), {"landmark": [_L(a / W, b / H, 0) for a, b, _ in px]})()]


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
