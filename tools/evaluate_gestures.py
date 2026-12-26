"""Công cụ ghi nhận thử nghiệm độ chính xác cử chỉ (Bảng 4.2 - Chương 4).

Chạy ở chế độ dry-run (không điều khiển chuột thật), hỗ trợ 100 lần/cử chỉ hoặc --trials N,
phân loại Đúng (TP) / Nhận nhầm (FP) / Bỏ sót (FN) và xuất JSON/CSV.
"""
import argparse
import csv
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import db  # noqa: E402
from vision import VisionWorker  # noqa: E402

GESTURE_SPECS = [
    ("left_click", "Nháy mắt trái (Click trái)", lambda ev: ev == "left_click", 3.5),
    ("right_click", "Nháy mắt phải (Click phải)", lambda ev: ev == "right_click", 3.5),
    ("double_click", "Nháy đúp mắt trái (Double-click)", lambda ev: ev == "double_click", 4.0),
    ("scroll", "Mở miệng + ngẩng/cúi (Cuộn trang)", lambda ev: ev.startswith("scroll:"), 4.0),
    ("pause", "Nhắm 2 mắt rồi há miệng, giữ 1s (Tạm dừng)", lambda ev: ev == "pause", 4.5),
    ("blink_ignore", "Chớp mắt tự nhiên (Bỏ qua)", None, 2.5),
]


def _classify(events, matcher):
    """Trả về ('tp' | 'fp' | 'fn', danh_sách_sự_kiện)."""
    if matcher is None:
        return ("fp" if events else "tp"), events
    if not events:
        return "fn", events
    if any(matcher(e) for e in events) and all(matcher(e) for e in events):
        return "tp", events
    return "fp", events


def run_suite(args):
    db.init()
    worker = VisionWorker(params=db.get_profile("default"), dry_run=True)
    ev_lock = threading.Lock()
    ev_buf = []

    def _on_ev(evs):
        with ev_lock:
            ev_buf.extend(evs)

    worker._on_events = _on_ev
    worker.start()

    print("Đang mở camera và khởi tạo MediaPipe...")
    t_wait = time.perf_counter()
    while time.perf_counter() - t_wait < 10.0:
        st = worker.get_status()
        if st.get("error"):
            print("Lỗi:", st["error"])
            worker.stop()
            return
        if st.get("cam_ok") and st.get("face"):
            break
        time.sleep(0.2)

    specs = GESTURE_SPECS if args.gesture == "all" else [g for g in GESTURE_SPECS if g[0] == args.gesture]
    results = []
    try:
        for key, label, matcher, default_win in specs:
            win = args.timeout if args.timeout is not None else default_win
            tp = fp = fn = 0
            print(f"\n=== Cử chỉ: {label} ({args.trials} lần, cửa sổ {win:.1f}s/lần) ===")
            for i in range(1, args.trials + 1):
                cmd = input(f"[{key}] Lần {i}/{args.trials} - Nhấn Enter để bắt đầu (s=bỏ qua, q=dừng): ").strip().lower()
                if cmd == "q":
                    break
                if cmd == "s":
                    continue
                with ev_lock:
                    ev_buf.clear()
                worker.set_active(True)
                t0 = time.perf_counter()
                captured = []
                while time.perf_counter() - t0 < win:
                    time.sleep(0.05)
                    with ev_lock:
                        if ev_buf:
                            captured.extend(ev_buf)
                            ev_buf.clear()
                    if matcher is not None and any(matcher(e) for e in captured):
                        if key != "scroll":
                            break
                worker.set_active(False)
                outcome, evs = _classify(captured, matcher)
                if outcome == "tp":
                    tp += 1
                    tag = "ĐÚNG (TP)"
                elif outcome == "fp":
                    fp += 1
                    tag = "NHẬN NHẦM (FP)"
                else:
                    fn += 1
                    tag = "BỎ SÓT (FN)"
                print(f"  -> {tag} | events={evs}")

            total = tp + fp + fn
            row = {
                "gesture": key,
                "label": label,
                "trials": total,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "accuracy_pct": round(100.0 * tp / total, 2) if total else 0.0,
                "false_pos_pct": round(100.0 * fp / total, 2) if total else 0.0,
                "miss_pct": round(100.0 * fn / total, 2) if total else 0.0,
            }
            results.append(row)
    finally:
        worker.stop()

    print("\n=== TỔNG HỢP ĐỘ CHÍNH XÁC CỬ CHỈ (Bảng 4.2) ===")
    for r in results:
        print(
            f"{r['label']:36s} | n={r['trials']:3d} | "
            f"Đúng={r['accuracy_pct']:6.2f}% | Nhầm={r['false_pos_pct']:6.2f}% | Sót={r['miss_pct']:6.2f}%"
        )

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump({"results": results}, f, ensure_ascii=False, indent=2)
    if args.out_csv and results:
        os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)


def main():
    ap = argparse.ArgumentParser(description="Đánh giá độ chính xác nhận diện cử chỉ (Bảng 4.2)")
    ap.add_argument("--trials", type=int, default=100, help="Số lần thử mỗi cử chỉ (mặc định 100)")
    ap.add_argument(
        "--gesture",
        default="all",
        choices=["all"] + [g[0] for g in GESTURE_SPECS],
        help="Chọn 1 cử chỉ hoặc all",
    )
    ap.add_argument("--timeout", type=float, default=None, help="Thời gian tối đa mỗi lần thử (giây)")
    ap.add_argument("--out-json", help="Xuất kết quả ra file JSON")
    ap.add_argument("--out-csv", help="Xuất kết quả ra file CSV")
    run_suite(ap.parse_args())


if __name__ == "__main__":
    main()
