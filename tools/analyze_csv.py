"""Phân tích file CSV sinh ra bởi `python app.py --log <file.csv>` cho Chương 4."""
import argparse
import csv
from collections import Counter
import numpy as np


def analyze(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    if not rows:
        print("CSV rỗng:", path)
        return

    t = np.array([float(r["t"]) for r in rows])
    fps = np.array([float(r["fps"]) for r in rows])
    inf = np.array([float(r["infer_ms"]) for r in rows])
    e2e = np.array([float(r["e2e_ms"]) for r in rows]) if "e2e_ms" in rows[0] else None
    el = np.array([float(r["ear_l"]) for r in rows])
    er = np.array([float(r["ear_r"]) for r in rows])
    mar = np.array([float(r["mar"]) for r in rows])

    gestures = Counter(r["gesture"] for r in rows)
    events = Counter()
    for r in rows:
        if r["events"]:
            for ev in r["events"].split("|"):
                events[ev] += 1

    dur_s = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    clicks = events["left_click"] + events["right_click"] + events["double_click"]
    false_cpm = (clicks / (dur_s / 60.0)) if dur_s > 0 else 0.0

    print(f"=== Phân tích {path} ===")
    print(f"Số khung: {len(rows)} | Thời lượng: {dur_s:.1f} s")
    print(f"FPS: mean={fps.mean():.2f}, max={fps.max():.2f}, min={fps.min():.2f}")
    print(f"Infer (ms): mean={inf.mean():.2f}, p95={np.percentile(inf, 95):.2f}, max={inf.max():.2f}")
    if e2e is not None:
        print(f"E2E (ms): mean={e2e.mean():.2f}, p95={np.percentile(e2e, 95):.2f}, max={e2e.max():.2f}")
    print(f"EAR trái: mean={el.mean():.3f}, std={el.std():.3f}, min={el.min():.3f}, max={el.max():.3f}")
    print(f"EAR phải: mean={er.mean():.3f}, std={er.std():.3f}, min={er.min():.3f}, max={er.max():.3f}")
    print(f"MAR: mean={mar.mean():.3f}, std={mar.std():.3f}, min={mar.min():.3f}, max={mar.max():.3f}")
    print("Trạng thái cử chỉ:", dict(gestures))
    print("Sự kiện phát sinh:", dict(events))
    print(f"Tổng click: {clicks} ({false_cpm:.2f} click/phút)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path", help="Đường dẫn file CSV từ --log")
    args = ap.parse_args()
    analyze(args.csv_path)
