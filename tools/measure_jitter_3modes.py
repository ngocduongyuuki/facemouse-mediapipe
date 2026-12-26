"""Đo độ lệch chuẩn tọa độ X, Y con trỏ ở 1920x1080 khi giữ đầu cố định 10s cho 3 chế độ (Bảng 4.4):
1. Thô (không lọc)
2. Trung bình trượt (cửa sổ 5 khung)
3. Bộ lọc kết hợp CŨ (PnP 6 điểm + Savitzky-Golay + vùng chết cứng + 1€ trên pixel, trước 25/12/2026)
4. Hệ MỚI (PnP 50 điểm cứng + 1€ trên góc đầu + vùng chết mềm có khóa dừng), đúng như vision.py hiện tại
Cả 4 chế độ chạy song song trên CÙNG các khung hình nên so sánh công bằng.
"""
import argparse
from collections import deque
import csv
import json
import os
import sys
import time
import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
import geometry as G
from filters import LastSavgol, MotionGate, OneEuro, SoftDeadzone2D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--w", type=int, default=1920)
    ap.add_argument("--h", type=int, default=1080)
    ap.add_argument("--out-json", help="Xuất kết quả ra file JSON")
    ap.add_argument("--out-csv", help="Xuất kết quả ra file CSV")
    args = ap.parse_args()

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, config.CAMERA_BUFFER)

    fm = mp.solutions.face_mesh.FaceMesh(**config.FACE_MESH)
    clahe = cv2.createCLAHE(clipLimit=config.CLAHE_CLIP, tileGridSize=config.CLAHE_TILE)
    p = dict(config.DEFAULTS)

    for _ in range(15):
        cap.read()

    raw_xy, ma_xy, comb_xy, new_xy = [], [], [], []
    ma_buf_x, ma_buf_y = deque(maxlen=5), deque(maxlen=5)
    sg_y, sg_p = LastSavgol(), LastSavgol()
    mc = config.one_euro_mincutoff(p["smoothing_factor"])
    oe_x = OneEuro(mincutoff=mc, beta=config.ONE_EURO_BETA, dcutoff=config.ONE_EURO_DCUTOFF)
    oe_y = OneEuro(mincutoff=mc, beta=config.ONE_EURO_BETA, dcutoff=config.ONE_EURO_DCUTOFF)
    last_c = None
    # hệ mới
    model = None
    if config.HEAD_MODEL_FILE and os.path.exists(config.HEAD_MODEL_FILE):
        model = np.load(config.HEAD_MODEL_FILE)
        print("Dùng mô hình đầu đã hiệu chỉnh:", config.HEAD_MODEL_FILE)
    boot = []
    n_mc = config.pose_mincutoff(p["smoothing_factor"])
    n_yaw = OneEuro(mincutoff=n_mc, beta=config.POSE_ONE_EURO_BETA, dcutoff=config.POSE_ONE_EURO_DCUTOFF)
    n_pitch = OneEuro(mincutoff=n_mc, beta=config.POSE_ONE_EURO_BETA, dcutoff=config.POSE_ONE_EURO_DCUTOFF)
    leash = SoftDeadzone2D(config.LEASH_RX, config.LEASH_RY, config.LEASH_LOCK_AFTER_S, config.LEASH_LOCK_GAIN,
                           config.LEASH_UNLOCK_S)
    gate = MotionGate(config.GATE_MOVE_DEG, config.GATE_MOVE_SPEED, config.GATE_STOP_SPEED,
                      config.GATE_STOP_S, config.GATE_WIN_S, config.GATE_OFFSET_TAU_S,
                      config.GATE_REARM_S, config.GATE_REARM_DEG, config.GATE_REARM_SPEED)
    neutral_old = neutral_new = None   # lấy góc trung tính = trung vị 1 s đầu cho từng hệ

    t0 = time.perf_counter()
    while time.perf_counter() - t0 < args.seconds:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        if config.USE_CLAHE:
            l, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
            frame = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)
        res = fm.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        now = time.perf_counter()
        lms = res.multi_face_landmarks
        if not lms or len(lms[0].landmark) < 478:
            continue
        px = np.array([[lm.x * config.FRAME_W, lm.y * config.FRAME_H, lm.z * config.FRAME_W] for lm in lms[0].landmark])
        pose = G.head_pose(px, config.FRAME_W, config.FRAME_H)
        if model is None:
            boot.append(px)
            if len(boot) >= config.HEAD_MODEL_BOOT_FRAMES:
                model = G.build_head_model(boot)
                boot = []
            continue
        pose_new = G.head_pose_rigid(px, config.FRAME_W, config.FRAME_H, model)
        if pose is None or pose_new is None:
            continue
        if neutral_old is None:
            neutral_old, neutral_new, warm = [], [], now
        if now - warm < 1.0:                                   # 1 s khởi động: lấy góc trung tính, chưa tính số liệu
            neutral_old.append(pose)
            neutral_new.append(pose_new)
            continue
        if isinstance(neutral_old, list):
            neutral_old = np.median(neutral_old, axis=0)
            neutral_new = np.median(neutral_new, axis=0)
        po = dict(p, neutral_yaw=float(neutral_old[0]), neutral_pitch=float(neutral_old[1]))
        pn = dict(p, neutral_yaw=float(neutral_new[0]), neutral_pitch=float(neutral_new[1]))
        hx, hy = G.head_vec(pose[0], pose[1], po)

        # 1. Thô (PnP 6 điểm, không lọc)
        xr, yr = G.map_to_screen(hx, hy, p["sensitivity"], args.w, args.h)
        raw_xy.append((xr, yr))

        # 2. Trung bình trượt (cửa sổ 5)
        ma_buf_x.append(xr)
        ma_buf_y.append(yr)
        ma_xy.append((float(np.mean(ma_buf_x)), float(np.mean(ma_buf_y))))

        # 3. Hệ cũ: SG(5,2) trên góc + vùng chết cứng 0.015 + 1€ trên pixel
        c = G.head_vec(sg_y.push(pose[0]), sg_p.push(pose[1]), po)
        if last_c is None or max(abs(c[0] - last_c[0]), abs(c[1] - last_c[1])) >= 0.015:
            last_c = c
        xc, yc = G.map_to_screen(last_c[0], last_c[1], p["sensitivity"], args.w, args.h)
        comb_xy.append((oe_x.filter(xc, now), oe_y.filter(yc, now)))

        # 4. Hệ mới: PnP 50 điểm cứng + 1€ trên góc + vùng chết mềm có khóa dừng
        fyaw, fpitch = n_yaw.filter(pose_new[0], now), n_pitch.filter(pose_new[1], now)
        if config.CURSOR_HOLD_MODE == "gate":
            a = G.head_vec(*gate.update(fyaw, fpitch, now), pn)
        else:
            cn = G.head_vec(fyaw, fpitch, pn)
            a = leash.update(cn[0], cn[1], now)
        new_xy.append(tuple(round(v) for v in G.map_to_screen(a[0], a[1], p["sensitivity"], args.w, args.h)))

    cap.release()
    rows = []
    print(f"Mẫu thu được: {len(raw_xy)} khung trong {args.seconds:.1f}s (màn hình {args.w}x{args.h})")
    for key, label, arr in [
        ("raw", "Thô", raw_xy),
        ("moving_avg_w5", "Trung bình trượt (W=5)", ma_xy),
        ("old_savgol_one_euro", "Hệ cũ (SG+DZ cứng+1€ px)", comb_xy),
        ("new_rigid_leash", "Hệ mới (PnP50+1€ góc+khóa theo vận tốc)", new_xy),
    ]:
        a = np.array(arr)
        sx = round(float(a[:, 0].std()), 2) if len(a) else 0.0
        sy = round(float(a[:, 1].std()), 2) if len(a) else 0.0
        moving = round(100.0 * float(np.mean(np.hypot(*np.diff(np.round(a), axis=0).T) >= 1)), 1) if len(a) > 1 else 0.0
        max_step = round(float(np.hypot(*np.diff(a, axis=0).T).max()), 1) if len(a) > 1 else 0.0
        print(f"{label:30s}: std_X = {sx:6.2f} px, std_Y = {sy:6.2f} px, khung con trỏ đổi chỗ = {moving:5.1f}%, "
              f"bước lớn nhất = {max_step:6.1f} px")
        rows.append({"mode": key, "label": label, "std_x_px": sx, "std_y_px": sy, "moving_frames_pct": moving,
                     "max_step_px": max_step, "samples": len(raw_xy), "seconds": args.seconds,
                     "width": args.w, "height": args.h})

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump({"samples": len(raw_xy), "seconds": args.seconds, "width": args.w, "height": args.h, "modes": rows},
                      f, ensure_ascii=False, indent=2)
    if args.out_csv:
        os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
