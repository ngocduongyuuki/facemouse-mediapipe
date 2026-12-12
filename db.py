"""SQLite: bảng user_profiles theo Bảng 3.2. Mỗi thao tác mở một kết nối riêng (an toàn với luồng của Flask)."""
from contextlib import closing
import sqlite3

import config

_COLS = list(config.DEFAULTS.keys())


def _conn(path):
    c = sqlite3.connect(path)
    c.row_factory = sqlite3.Row
    return c


def init(path=config.DB_FILE):
    with closing(_conn(path)) as c, c:
        c.execute(
            """CREATE TABLE IF NOT EXISTS user_profiles (
                profile_id INTEGER PRIMARY KEY,
                profile_name TEXT NOT NULL UNIQUE,
                neutral_yaw REAL DEFAULT 0.0,
                neutral_pitch REAL DEFAULT 0.0,
                ear_threshold REAL DEFAULT 0.20,
                mar_threshold REAL DEFAULT 0.55,
                sensitivity REAL DEFAULT 1.25,
                smoothing_factor REAL DEFAULT 0.35,
                yaw_max REAL DEFAULT 18.0,
                pitch_max REAL DEFAULT 14.0,
                dwell_time REAL DEFAULT 0.25,
                gaze_alpha REAL DEFAULT 0.30,
                min_cutoff REAL DEFAULT 0.80,
                beta REAL DEFAULT 0.015,
                deadzone_px REAL DEFAULT 6.0
            )"""
        )
        # Tự động bổ sung cột mới nếu file SQLite cũ chưa có
        existing = {r["name"] for r in c.execute("PRAGMA table_info(user_profiles)")}
        for col, default_val in config.DEFAULTS.items():
            if col not in existing:
                c.execute(f"ALTER TABLE user_profiles ADD COLUMN {col} REAL DEFAULT {float(default_val)}")


def list_profiles(path=config.DB_FILE):
    with closing(_conn(path)) as c:
        return [dict(r) for r in c.execute("SELECT * FROM user_profiles ORDER BY profile_name")]


def get_profile(name, path=config.DB_FILE):
    with closing(_conn(path)) as c:
        r = c.execute("SELECT * FROM user_profiles WHERE profile_name = ?", (name,)).fetchone()
    return {k: r[k] for k in _COLS} if r else None


def save_profile(name, params, path=config.DB_FILE):
    vals = [float(params[k]) for k in _COLS]
    sets = ", ".join("%s = excluded.%s" % (k, k) for k in _COLS)
    with closing(_conn(path)) as c, c:
        c.execute(
            "INSERT INTO user_profiles (profile_name, %s) VALUES (?, %s) "
            "ON CONFLICT(profile_name) DO UPDATE SET %s" % (", ".join(_COLS), ", ".join("?" * len(_COLS)), sets),
            [name] + vals,
        )
