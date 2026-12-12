"""Máy chủ Flask cục bộ (Bảng 2.2) và điểm khởi chạy. Chạy: python app.py"""
import argparse
import threading
import webbrowser

from flask import Flask, Response, jsonify, render_template, request

import config
import db
from vision import VisionWorker


def create_app(worker, db_path=config.DB_FILE):
    app = Flask(__name__)

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/video_feed")
    def video_feed():
        def gen():
            last = -1
            while True:
                last, jpg = worker.wait_jpeg(last)
                if jpg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/api/status")
    def status():
        return jsonify(worker.get_status())

    @app.route("/api/toggle", methods=["POST"])
    def toggle():
        worker.set_active(bool((request.get_json(silent=True) or {}).get("active")))
        return jsonify(ok=True, active=worker.active)

    @app.route("/api/calibrate", methods=["POST"])
    def calibrate():
        worker.start_calibration()
        return jsonify(ok=True)

    @app.route("/api/config", methods=["POST"])
    def set_config():
        d = request.get_json(silent=True) or {}
        m = {"sensitivity": "sensitivity", "smoothing": "smoothing_factor",
             "ear_th": "ear_threshold", "mar_th": "mar_threshold"}
        upd = {m[k]: d[k] for k in m if k in d}
        upd.update({k: d[k] for k in config.DEFAULTS if k in d})  # tên cột CSDL (dùng khi nạp hồ sơ)
        worker.set_params(upd)
        return jsonify(ok=True, params=worker.get_params())

    @app.route("/api/beauty", methods=["GET", "POST"])
    def beauty():
        if request.method == "GET":
            return jsonify(worker.get_beauty())
        d = request.get_json(silent=True) or {}
        worker.set_beauty(d)
        return jsonify(ok=True, beauty=worker.get_beauty())

    @app.route("/api/profiles", methods=["GET", "POST"])
    def profiles():
        if request.method == "GET":
            return jsonify(db.list_profiles(db_path))
        name = ((request.get_json(silent=True) or {}).get("name") or "").strip()
        if not name:
            return jsonify(ok=False, error="Thiếu tên hồ sơ"), 400
        db.save_profile(name, worker.get_params(), db_path)
        return jsonify(ok=True)

    return app


def main():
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
