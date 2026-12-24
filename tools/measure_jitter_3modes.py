"""Đo độ lệch chuẩn tọa độ X, Y con trỏ ở 1920x1080 khi giữ đầu cố định 10s cho 3 chế độ (Bảng 4.4):
1. Thô (không lọc)
2. Trung bình trượt (cửa sổ 5 khung)
3. Bộ lọc kết hợp (Savitzky-Golay + OneEuro như hệ thống)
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
from filters import LastSavgol, OneEuro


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

    raw_xy, ma_xy, comb_xy = [], [], []
    ma_buf_x, ma_buf_y = deque(maxlen=5), deque(maxlen=5)
    sg_gx, sg_gy = LastSavgol(), LastSavgol()
    oe_x = OneEuro(mincutoff=config.one_euro_mincutoff(p["smoothing_factor"]), beta=config.ONE_EURO_BETA)
    oe_y = OneEuro(mincutoff=config.one_euro_mincutoff(p["smoothing_factor"]), beta=config.ONE_EURO_BETA)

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
        if pose is None:
            continue
        hx, hy = G.head_vec(pose[0], pose[1], p)
        gx, gy = G.gaze(px)

        # 1. Thô
        cx_r, cy_r = G.cursor_vec(hx, hy, gx, gy, p["gaze_alpha"])
        xr, yr = G.map_to_screen(cx_r, cy_r, p["sensitivity"], args.w, args.h)
        raw_xy.append((xr, yr))

        # 2. Trung bình trượt (cửa sổ 5)
        ma_buf_x.append(xr)
        ma_buf_y.append(yr)
        ma_xy.append((float(np.mean(ma_buf_x)), float(np.mean(ma_buf_y))))

        # 3. Kết hợp (Savitzky-Golay + OneEuro)
        sgx, sgy = sg_gx.push(gx), sg_gy.push(gy)
        cx_c, cy_c = G.cursor_vec(hx, hy, sgx, sgy, p["gaze_alpha"])
        xc, yc = G.map_to_screen(cx_c, cy_c, p["sensitivity"], args.w, args.h)
        comb_xy.append((oe_x.filter(xc, now), oe_y.filter(yc, now)))

    cap.release()
    rows = []
    print(f"Mẫu thu được: {len(raw_xy)} khung trong {args.seconds:.1f}s (màn hình {args.w}x{args.h})")
    for key, label, arr in [
        ("raw", "Thô", raw_xy),
        ("moving_avg_w5", "Trung bình trượt (W=5)", ma_xy),
        ("savgol_one_euro", "Bộ lọc kết hợp (SG+1€)", comb_xy),
    ]:
        a = np.array(arr)
        sx = round(float(a[:, 0].std()), 2) if len(a) else 0.0
        sy = round(float(a[:, 1].std()), 2) if len(a) else 0.0
        print(f"{label:28s}: std_X = {sx:.2f} px, std_Y = {sy:.2f} px")
        rows.append({"mode": key, "label": label, "std_x_px": sx, "std_y_px": sy,
                     "samples": len(raw_xy), "seconds": args.seconds, "width": args.w, "height": args.h})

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
