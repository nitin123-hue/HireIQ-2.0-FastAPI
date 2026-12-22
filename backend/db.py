"""SQLite storage: salted password hashes, expiring hashed bearer tokens and summary-only history."""
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

def database_path():
    return Path(os.environ.get("HIREIQ_DB", str(Path(__file__).resolve().parents[1] / "runtime/hireiq.sqlite3")))

@contextmanager
def connect():
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=20)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    try:
        with con:
            yield con
    finally:
        con.close()

def init():
    with connect() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL, salt TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions (digest TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
            expires REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
            created_at TEXT DEFAULT CURRENT_TIMESTAMP, label TEXT NOT NULL, summary TEXT NOT NULL);
        """)

def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()

def password_hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 600_000).hex()

def register(username, password):
    salt = secrets.token_hex(16)
    with connect() as con:
        cur = con.execute("INSERT INTO users(username,password_hash,salt) VALUES(?,?,?)",
                          (username, password_hash(password, salt), salt))
        return cur.lastrowid

def login(username, password):
    with connect() as con:
        user = con.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        actual = password_hash(password, user["salt"] if user else "00"*16)
        if not user or not hmac.compare_digest(actual, user["password_hash"]):
            return None
        token = secrets.token_urlsafe(32)
        con.execute("DELETE FROM sessions WHERE expires<=?", (time.time(),))
        con.execute("INSERT INTO sessions VALUES(?,?,?)", (digest(token), user["id"], time.time()+86400))
        return token

def authenticate(token):
    with connect() as con:
        row = con.execute("SELECT user_id FROM sessions WHERE digest=? AND expires>?",
                          (digest(token), time.time())).fetchone()
        return row["user_id"] if row else None

def logout(token):
    with connect() as con:
        con.execute("DELETE FROM sessions WHERE digest=?", (digest(token),))

def save_history(user, label, summary):
    with connect() as con:
        return con.execute("INSERT INTO history(user_id,label,summary) VALUES(?,?,?)",
                           (user, label, json.dumps(summary, allow_nan=False))).lastrowid

def history(user):
    with connect() as con:
        rows = con.execute("SELECT id,created_at,label,summary FROM history WHERE user_id=? ORDER BY id DESC LIMIT 100", (user,)).fetchall()
        return [{**dict(r), "summary": json.loads(r["summary"])} for r in rows]

def update_history(user, item, label):
    with connect() as con:
        return con.execute("UPDATE history SET label=? WHERE id=? AND user_id=?", (label,item,user)).rowcount

def delete_history(user, item):
    with connect() as con:
        return con.execute("DELETE FROM history WHERE id=? AND user_id=?", (item,user)).rowcount

def replace_history(user, item, label, summary):
    with connect() as con:
        return con.execute("UPDATE history SET label=?, summary=? WHERE id=? AND user_id=?",
                           (label,json.dumps(summary,allow_nan=False),item,user)).rowcount
