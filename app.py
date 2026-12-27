"""Máy chủ web cục bộ Flask và điểm khởi chạy của hệ thống FaceMouse (Bảng 2.2).
Cung cấp giao diện điều khiển HTML, luồng video MJPEG và các REST API cấu hình, hiệu chỉnh,
quản lý hồ sơ người dùng. Chạy trực tiếp bằng: python app.py"""
import argparse
import threading
import webbrowser

from flask import Flask, Response, jsonify, render_template, request

import config
import db
from vision import VisionWorker


def create_app(worker, db_path=config.DB_FILE):
    """Khởi tạo ứng dụng Flask và gắn các route điều khiển/truyền video với luồng VisionWorker.
    Đầu vào: worker (VisionWorker), db_path (đường dẫn SQLite). Đầu ra: đối tượng Flask app."""
    db.init(db_path)
    app = Flask(__name__)

    @app.route("/")
    def index():
        """Phục vụ trang giao diện điều khiển chính (templates/index.html)."""
        return render_template("index.html")

    @app.route("/video_feed")
    def video_feed():
        """Phát luồng video MJPEG trực tiếp từ camera kèm lớp phủ điểm mốc."""
        def gen():
            last = -1
            worker.stream_enter()
            try:
                while not worker._stop_ev.is_set():
                    last, jpg = worker.wait_jpeg(last)
                    if jpg:
                        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            finally:
                worker.stream_exit()
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/api/status")
    def status():
        """Trả về JSON trạng thái thời gian thực (FPS, EAR/MAR, góc đầu, cử chỉ, tham số, hiệu chỉnh)."""
        return jsonify(worker.get_status())

    @app.route("/api/toggle", methods=["POST"])
    def toggle():
        """Bật hoặc tắt trạng thái điều khiển chuột dựa trên trường JSON {'active': bool}."""
        worker.set_active(bool((request.get_json(silent=True) or {}).get("active")))
        return jsonify(ok=True, active=worker.active)

    @app.route("/api/calibrate", methods=["POST"])
    def calibrate():
        """Khởi động quy trình hiệu chỉnh nhanh 10 giây (góc trung tính, ngưỡng mắt/miệng, mô hình 3D)."""
        worker.start_calibration()
        return jsonify(ok=True)

    @app.route("/api/config", methods=["POST"])
    def set_config():
        """Cập nhật trực tiếp các tham số đang chạy từ thanh trượt giao diện hoặc khi nạp hồ sơ."""
        d = request.get_json(silent=True) or {}
        m = {"sensitivity": "sensitivity", "smoothing": "smoothing_factor",
             "ear_th": "ear_threshold", "mar_th": "mar_threshold"}
        upd = {m[k]: d[k] for k in m if k in d}
        upd.update({k: d[k] for k in config.DEFAULTS if k in d})  # tên cột CSDL (dùng khi nạp hồ sơ)
        worker.set_params(upd)
        return jsonify(ok=True, params=worker.get_params())

    @app.route("/api/profiles", methods=["GET", "POST"])
    def profiles():
        """GET: trả danh sách hồ sơ từ SQLite. POST: lưu tham số hiện tại theo {'name': ...}."""
        if request.method == "GET":
            return jsonify(db.list_profiles(db_path))
        name = ((request.get_json(silent=True) or {}).get("name") or "").strip()
        if not name:
            return jsonify(ok=False, error="Thiếu tên hồ sơ"), 400
        db.save_profile(name, worker.get_params(), db_path)
        return jsonify(ok=True, name=name)

    @app.route("/api/profiles/delete", methods=["POST", "DELETE"])
    def delete_profile():
        """Xóa hồ sơ theo tên (POST JSON hoặc DELETE query); chặn xóa hồ sơ mặc định 'default'."""
        d = request.get_json(silent=True) or {}
        name = (d.get("name") or request.args.get("name") or "").strip()
        if not name:
            return jsonify(ok=False, error="Thiếu tên hồ sơ"), 400
        if name == "default":
            return jsonify(ok=False, error="Không thể xóa hồ sơ mặc định 'default'"), 400
        if not db.delete_profile(name, db_path):
            return jsonify(ok=False, error="Không tìm thấy hồ sơ"), 404
        return jsonify(ok=True, name=name)

    return app


def main():
    """Điểm khởi chạy chương trình: đọc tham số CLI, bật DPI-aware, chạy VisionWorker và Flask."""
    # --- [Bước 1] Phân tích tham số dòng lệnh & bật DPI-aware Windows ---
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", help="ghi nhật ký CSV từng khung hình (fps, infer_ms, EAR, MAR, cử chỉ)")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="không điều khiển chuột thật")
    a = ap.parse_args()
    try:  # [RS] khai báo DPI-aware để toạ độ pyautogui.size() không lệch khi Windows scale 125-150%
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass
    # --- [Bước 2] Khởi tạo CSDL, luồng thị giác & mở máy chủ Flask ---
    db.init()
    worker = VisionWorker(params=db.get_profile("default"), log_path=a.log, dry_run=a.dry_run)  # FR5: nạp hồ sơ "default"
    worker.start()
    url = "http://%s:%d" % (config.HOST, config.PORT)
    if not a.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    print("Mở", url)
    create_app(worker).run(host=config.HOST, port=config.PORT, threaded=True, use_reloader=False)  # [RS] tắt reloader


if __name__ == "__main__":
    main()
