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


def delete_profile(name, path=config.DB_FILE):
    if name == "default":
        return False
    with closing(_conn(path)) as c, c:
        cur = c.execute("DELETE FROM user_profiles WHERE profile_name = ?", (name,))
        return cur.rowcount > 0
