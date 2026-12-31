"""SQLite データバンクへの書き込み（同じキーは上書き＝何度実行しても同じ結果になる）。"""
import sqlite3
from datetime import datetime

from . import config


def connect() -> sqlite3.Connection:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.DB_PATH, timeout=60)  # 読んでいる処理があれば待つ（既定は5秒。2026-12-31）
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(config.SCHEMA_PATH.read_text(encoding="utf-8"))
    return con


def upsert(con: sqlite3.Connection, table: str, rows: list[dict], keys: tuple[str, ...]) -> None:
    """rows を挿入。主キーが既にあれば、渡された列だけ更新する（他ソースの列は残す）。"""
    for row in rows:
        cols = list(row)
        updates = [c for c in cols if c not in keys]
        sql = (f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))}) "
               f"ON CONFLICT ({','.join(keys)}) DO "
               + (f"UPDATE SET {','.join(f'{c}=excluded.{c}' for c in updates)}" if updates else "NOTHING"))
        con.execute(sql, [row[c] for c in cols])


def log_fetch(con, source: str, key: str, status: str, note: str | None = None) -> None:
    con.execute(
        "INSERT INTO fetch_log VALUES (?,?,?,?,?) ON CONFLICT(source,key) DO UPDATE SET "
        "status=excluded.status, note=excluded.note, fetched_at=excluded.fetched_at",
        (source, key, status, note, datetime.now().isoformat(timespec="seconds")),
    )
