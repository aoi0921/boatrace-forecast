"""3年分のデータ取得を、Claude と切り離して最後まで走らせる常駐用スクリプト。

- Windows タスクスケジューラから「ログオン時」と「30分ごと」に起動される。
  止まっていれば再開し、既に動いていれば（ロック中）何もせず終わる＝二重アクセスしない。
- 実行中は Windows にスリープしないよう要求する（設定は変えない。プロセス終了で自動解除）。
- 取得済みファイルはキャッシュから読むため、何度再起動しても続きから進む。
- 403/429（アクセス制限の合図）を受けたら6時間休止する。サイトに負荷をかけ続けない。
- 全件そろったら data/FETCH_DONE.json を作り、自分のスケジュールタスクを削除して終了する。
"""
import ctypes
import json
import logging
import msvcrt
import subprocess
import sys
import time
import traceback
from datetime import date, datetime
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boatrace import config, db, pipeline  # noqa: E402
from boatrace.http_client import AccessRestricted  # noqa: E402

TASK_NAME = "BoatRaceDataFetch"
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
MAX_UNEXPECTED_ERRORS = 5


def setup_logging() -> None:
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=config.LOG_DIR / f"full_fetch_{datetime.now():%Y%m%d}.log",
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", encoding="utf-8",
    )
    # 画面なし(pythonw)では print の出力が消えるため、進捗の print もログに流す
    sys.stdout = _PrintToLog()


class _PrintToLog:
    def write(self, text: str) -> None:
        if text.strip():
            logging.info(text.strip())

    def flush(self) -> None:
        pass


def acquire_lock():
    """ロックを取れなければ None（既に別プロセスが取得中）。プロセスが落ちればOSが自動解放する。"""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    fh = open(config.LOCK_PATH, "a+")
    try:
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        fh.close()
        return None
    return fh


def done_days(con, source: str) -> set[str]:
    return {r[0] for r in con.execute("SELECT key FROM fetch_log WHERE source=? AND status IN ('ok','not_found')", (source,))}


def remaining_beforeinfo(con, start: date, end: date) -> int:
    return con.execute(
        "SELECT COUNT(*) FROM races r WHERE race_date BETWEEN ? AND ? AND IFNULL(res_status,'') != '中止' "
        "AND NOT EXISTS (SELECT 1 FROM fetch_log f WHERE f.source='beforeinfo' AND f.key=r.race_id)",
        (start.isoformat(), end.isoformat()),
    ).fetchone()[0]


def run_once(start: date, end: date) -> bool:
    """1周分の取得。全件そろえば True。"""
    con = db.connect()
    try:
        have_periods = {r[0] for r in con.execute("SELECT key FROM fetch_log WHERE source='racer_period' AND status='ok'")}
        for code in config.FULL_PERIODS:
            if code not in have_periods:
                pipeline.load_racer_period(con, code)
                logging.info("racer_period %s", code)

        prog, res = done_days(con, "program"), done_days(con, "result")
        for d in pipeline.daterange(start, end):
            key = d.strftime("%Y%m%d")
            if key in prog and key in res:
                continue
            pipeline.load_daily_files(con, d)
            logging.info("daily %s", d)

        left = remaining_beforeinfo(con, start, end)
        logging.info("beforeinfo remaining %d", left)
        if left:
            pipeline.load_beforeinfo(con, start, end, progress_every=100, newest_first=True, skip_done=True)
        return remaining_beforeinfo(con, start, end) == 0
    finally:
        con.close()


def finish(start: date, end: date) -> None:
    con = sqlite_ro()
    summary = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "range": [start.isoformat(), end.isoformat()],
        "races": con.execute("SELECT COUNT(*) FROM races").fetchone()[0],
        "entries": con.execute("SELECT COUNT(*) FROM entries").fetchone()[0],
        "fetch_log": con.execute("SELECT source, status, COUNT(*) FROM fetch_log GROUP BY 1,2").fetchall(),
    }
    config.DONE_FLAG.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("ALL DONE %s", summary)
    # 役目を終えたので自動起動の登録を外す
    subprocess.run(["schtasks", "/Delete", "/TN", TASK_NAME, "/F"], capture_output=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def sqlite_ro():
    import sqlite3
    return sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)


def main() -> None:
    setup_logging()
    start, end = date.fromisoformat(config.FULL_START), date.fromisoformat(config.FULL_END)
    if config.DONE_FLAG.exists():
        subprocess.run(["schtasks", "/Delete", "/TN", TASK_NAME, "/F"], capture_output=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return
    lock = acquire_lock()
    if lock is None:
        return  # 既に取得中
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    logging.info("start pid=%s", __import__("os").getpid())
    errors = 0
    try:
        while True:
            try:
                if run_once(start, end):
                    finish(start, end)
                    return
                errors = 0
            except AccessRestricted as e:
                logging.warning("access restricted, pausing: %s", e)
                time.sleep(config.RESTRICTED_PAUSE_SEC)
            except requests.RequestException as e:
                logging.warning("network error, waiting: %s", e)
                time.sleep(config.NETWORK_ERROR_PAUSE_SEC)
            except Exception:  # noqa: BLE001 想定外は記録して少し待つ。続けば終了し次回起動に任せる
                errors += 1
                logging.error("unexpected error (%d)\n%s", errors, traceback.format_exc())
                if errors >= MAX_UNEXPECTED_ERRORS:
                    return
                time.sleep(config.NETWORK_ERROR_PAUSE_SEC)
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        lock.close()


if __name__ == "__main__":
    main()
