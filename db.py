"""Tầng lưu trữ SQLite của hệ thống FaceMouse (bảng user_profiles theo Bảng 3.2).
Quản lý khởi tạo CSDL, đọc/ghi/xóa hồ sơ cá nhân hóa (ngưỡng mắt/miệng, độ nhạy, độ mượt).
Mỗi thao tác mở một kết nối riêng và đóng ngay sau khi dùng để an toàn đa luồng với Flask."""
from contextlib import closing
import sqlite3

import config

_COLS = list(config.DEFAULTS.keys())


def _conn(path):
    """Mở kết nối SQLite tới tệp path với row_factory = sqlite3.Row để truy cập cột theo tên."""
    c = sqlite3.connect(path)
    c.row_factory = sqlite3.Row
    return c


def init(path=config.DB_FILE):
    """Khởi tạo bảng user_profiles nếu chưa tồn tại, đồng bộ cột và giá trị mặc định từ config.DEFAULTS."""
    cols_sql = ",\n                ".join(f"{k} REAL DEFAULT {float(v)}" for k, v in config.DEFAULTS.items())
    with closing(_conn(path)) as c, c:
        c.execute(
            f"""CREATE TABLE IF NOT EXISTS user_profiles (
                profile_id INTEGER PRIMARY KEY,
                profile_name TEXT NOT NULL UNIQUE,
                {cols_sql}
            )"""
        )


def list_profiles(path=config.DB_FILE):
    """Trả về danh sách dict toàn bộ hồ sơ người dùng, sắp xếp tăng dần theo profile_name."""
    with closing(_conn(path)) as c:
        return [dict(r) for r in c.execute("SELECT * FROM user_profiles ORDER BY profile_name")]


def get_profile(name, path=config.DB_FILE):
    """Đọc một hồ sơ theo tên (name); trả về dict các tham số trong config.DEFAULTS hoặc None nếu không có."""
    with closing(_conn(path)) as c:
        r = c.execute("SELECT * FROM user_profiles WHERE profile_name = ?", (name,)).fetchone()
    return {k: r[k] for k in _COLS} if r else None


def save_profile(name, params, path=config.DB_FILE):
    """Lưu hoặc ghi đè (upsert theo profile_name) toàn bộ tham số params của một hồ sơ vào SQLite."""
    vals = [float(params[k]) for k in _COLS]
    sets = ", ".join("%s = excluded.%s" % (k, k) for k in _COLS)
    with closing(_conn(path)) as c, c:
        c.execute(
            "INSERT INTO user_profiles (profile_name, %s) VALUES (?, %s) "
            "ON CONFLICT(profile_name) DO UPDATE SET %s" % (", ".join(_COLS), ", ".join("?" * len(_COLS)), sets),
            [name] + vals,
        )


def delete_profile(name, path=config.DB_FILE):
    """Xóa hồ sơ theo tên (chặn xóa 'default'). Trả về True nếu đã xóa, False nếu bị chặn hoặc không tồn tại."""
    if name == "default":
        return False
    with closing(_conn(path)) as c, c:
        cur = c.execute("DELETE FROM user_profiles WHERE profile_name = ?", (name,))
        return cur.rowcount > 0
