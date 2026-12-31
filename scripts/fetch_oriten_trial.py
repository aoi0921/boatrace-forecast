"""オリジナル展示データ（一周・まわり足・直線）の試し取り。CLAUDE.md「予測の改良の進め方」を参照。

PCが電源につながっている間だけ、1本ずつ間隔を空けて取り（昼は夜より広く空ける）、本番とは別の data/oriten_trial.db に残す。
途中で止まっても、次に動かしたときに続きから取る。拒否・混雑のしるしが出たら止め、人が確かめるまで動かさない。

  python scripts/fetch_oriten_trial.py --init         取る一覧を作る（本番のデータバンクは読むだけ）
  python scripts/fetch_oriten_trial.py                電源につながっている間だけ取る
  python scripts/fetch_oriten_trial.py --limit 5      動作確認（電源に関係なく5件だけ）
  python scripts/fetch_oriten_trial.py --status       進み具合
  python scripts/fetch_oriten_trial.py --snapshot 15  今日の公開済みの値を控える（翌日の値との照合用）
  python scripts/fetch_oriten_trial.py --live         締切前の値をためる（3場。予定タスクから5分おきに動かす）
"""
import argparse
import ctypes
import datetime as dt
import msvcrt
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boatrace import config  # noqa: E402

DB = config.DATA_DIR / "oriten_trial.db"
LOG = config.LOG_DIR / "oriten_trial.log"
LOCK = config.DATA_DIR / "oriten_trial.lock"
URL = "https://race.boatcast.jp/txt/{v:02d}/bc_oriten_{d}_{v:02d}_{r:02d}.txt"
VENUES = (4, 7, 15, 24)                          # 平和島・蒲郡・丸亀・大村
START, END = "2024-03-11", "2026-12-14"          # 最終テストの期間（2026-12-18 以降）は取らない
NIGHT = (dt.time(0, 10), dt.time(6, 45))         # この時間は config の間隔、それ以外は DAY_INTERVAL_SEC
DAY_INTERVAL_SEC = 5.0                           # レース開催中は相手が混むので広く空ける
SLOW_FACTOR, SLOW_MAX_SEC = 10, 60               # 返事が遅いときは、かかった時間の10倍まで空ける
MISS_CHECK = 12                                  # 403 がこの数続いたら、あるはずのファイルで拒否かどうかを確かめる
NET_ERRORS_MAX = 5
LIVE_VENUES = (4, 7, 15)                         # 締切前の値をためる場（大村は締切前に出ない疑いがあり除く）
LIVE_BEFORE_MIN = (1, 13)                        # 締切の何分前から何分前までに取るか
RECHECK_MAX, RECHECK_PER_RUN = 300, 5            # 後日の照合は合計300レースまで、1回に5件まで
REST_MINUTES = 60                                # 通信の失敗が続いたときに休む時間

SCHEMA = """
create table if not exists queue(venue integer, race_date text, race_no integer, deadline text,
  status text default 'todo', fetched_at text, last_modified text, body text,
  primary key(venue, race_date, race_no));
create index if not exists q_status on queue(status);
create table if not exists snapshot(venue integer, race_date text, race_no integer, deadline text,
  fetched_at text, last_modified text, body text, primary key(venue, race_date, race_no, fetched_at));
create table if not exists meta(key text primary key, value text);
"""


class Halt(Exception):
    """拒否・混雑のしるし。人が確かめるまで動かさない。"""


def log(msg):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    if sys.stdout:
        print(line, flush=True)


_last = 0.0
_took = 0.0


def get(venue, date, race):
    """(中身 or None, 最終更新)。None は 403・404＝ファイルなし。"""
    global _last, _took
    base = config.REQUEST_INTERVAL_SEC if in_night() else max(DAY_INTERVAL_SEC, config.REQUEST_INTERVAL_SEC)
    wait = max(base, min(_took * SLOW_FACTOR, SLOW_MAX_SEC)) - (time.monotonic() - _last)
    if wait > 0:
        time.sleep(wait)
    req = urllib.request.Request(URL.format(v=venue, d=date.replace("-", ""), r=race),
                                 headers={"User-Agent": config.USER_AGENT})
    began = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=config.REQUEST_TIMEOUT_SEC) as res:
            body = res.read().decode("utf-8")
            if not body.startswith("data="):
                raise Halt(f"想定と違う中身 {venue} {date} {race}R")
            return body, res.headers.get("Last-Modified")
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            return None, None
        raise Halt(f"HTTP {e.code} {venue} {date} {race}R") from e
    finally:
        _last = time.monotonic()
        _took = _last - began


def set_meta(con, key, value):
    con.execute("insert or replace into meta values(?,?)", (key, value))
    con.commit()


def get_meta(con, key):
    row = con.execute("select value from meta where key=?", (key,)).fetchone()
    return row and row[0]


def main_db():
    return sqlite3.connect(f"{config.DB_PATH.as_uri()}?mode=ro", uri=True, timeout=10)


def init(con):
    src = main_db()
    marks = ",".join("?" * len(VENUES))
    rows = src.execute(
        f"select venue_code, race_date, race_no, deadline_time from races "
        f"where venue_code in ({marks}) and race_date between ? and ?", (*VENUES, START, END)).fetchall()
    src.close()
    con.executemany("insert or ignore into queue(venue, race_date, race_no, deadline) values(?,?,?,?)", rows)
    con.commit()
    log(f"一覧を作った：{len(rows):,} レース")


def snapshot(con, n):
    today = dt.date.today().isoformat()
    now = f"{dt.datetime.now() + dt.timedelta(minutes=14):%H:%M}"   # 締切前の値も控える
    src = main_db()
    rows = src.execute(
        "select venue_code, race_date, race_no, deadline_time from races where race_date=? and deadline_time<=? "
        "and venue_code not in (2,3,6,17) order by deadline_time desc limit ?", (today, now, n)).fetchall()
    src.close()
    ok = 0
    for v, d, r, dl in rows:
        body, lm = get(v, d, r)
        if body:
            ok += 1
            con.execute("insert into snapshot values(?,?,?,?,?,?,?)",
                        (v, d, r, dl, dt.datetime.now().isoformat(timespec="seconds"), lm, body))
            con.commit()
    log(f"今日の値を控えた：{ok}/{len(rows)} レース")


def recheck(con, limit=-1):
    """前の日に控えたレースを1回だけ取り直す（翌日に作り直された値と同じかを後で照合する）。"""
    rows = con.execute("select venue, race_date, race_no, deadline from snapshot where race_date < ? "
                       "group by 1,2,3 having count(*) = 1 order by race_date limit ?",
                       (dt.date.today().isoformat(), limit)).fetchall()
    same = 0
    for v, d, r, dl in rows:
        body, lm = get(v, d, r)
        old = con.execute("select body from snapshot where venue=? and race_date=? and race_no=?", (v, d, r)).fetchone()[0]
        same += body == old
        con.execute("insert into snapshot values(?,?,?,?,?,?,?)",
                    (v, d, r, dl, dt.datetime.now().isoformat(timespec="seconds"), lm, body))
        con.commit()
    if rows:
        log(f"控えた値との照合：{same}/{len(rows)} レースが完全に一致")


def live_targets(con):
    """締切が近く、まだ控えていない今日のレース。

    race_id（YYYYMMDD_場_R）で範囲を絞る。race_date だけだと全件を読み、休止明けは1分以上つかんで
    自動更新の書き込みを止めた（2026-12-31）。"""
    now = dt.datetime.now()
    lo, hi = (f"{now + dt.timedelta(minutes=m):%H:%M}" for m in LIVE_BEFORE_MIN)
    if lo > hi:                                   # 日付をまたぐ時間はレースが無い
        return []
    src = main_db()
    rows = src.execute(
        f"select venue_code, race_date, race_no, deadline_time from races where race_id between ? and ? and race_date=? "
        f"and deadline_time between ? and ? and venue_code in ({','.join('?' * len(LIVE_VENUES))}) order by deadline_time",
        (f"{now:%Y%m%d}_", f"{now:%Y%m%d}_~", now.date().isoformat(), lo, hi, *LIVE_VENUES)).fetchall()
    src.close()
    return [r for r in rows if not con.execute(
        "select 1 from snapshot where venue=? and race_date=? and race_no=?", r[:3]).fetchone()]


def live(con):
    """締切前の値を1レース1回だけ控える。まだ出ていなければ、次の回にもう一度見る。"""
    rest = get_meta(con, "rest_until")
    if get_meta(con, "halted") or (rest and dt.datetime.now().isoformat() < rest):
        return
    try:
        for v, d, r, dl in live_targets(con):
            if f"{dt.datetime.now():%H:%M}" >= dl:
                continue
            body, lm = get(v, d, r)
            misses = 0 if body else int(get_meta(con, "live_misses") or 0) + 1
            if body:
                con.execute("insert into snapshot values(?,?,?,?,?,?,?)",
                            (v, d, r, dl, dt.datetime.now().isoformat(timespec="seconds"), lm, body))
            elif misses >= MISS_CHECK:            # 「まだ出ていない」のか「拒否」なのかを確かめる
                confirm_misses(con, [])
                misses = 0
            set_meta(con, "live_misses", str(misses))
        checked = con.execute("select count(*) from (select 1 from snapshot group by venue, race_date, race_no "
                              "having count(distinct substr(fetched_at,1,10)) > 1)").fetchone()[0]
        if checked < RECHECK_MAX:
            recheck(con, RECHECK_PER_RUN)
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        log(f"通信の失敗（締切前の値）：{e}")      # 続けて試さず、次の回に任せる


def keep_awake(on):
    """動いている間だけスリープを防ぐ（画面は消えてよい）。"""
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x1 if on else 0))


def status(con):
    for v, s, n in con.execute("select venue, status, count(*) from queue group by 1,2 order by 1,2"):
        print(config.VENUES[v], s, f"{n:,}")
    print("止めた理由：", get_meta(con, "halted"))


def in_night():
    return NIGHT[0] <= dt.datetime.now().time() < NIGHT[1]


class PowerStatus(ctypes.Structure):
    _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte),
                ("saver", ctypes.c_ubyte), ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]


def on_ac():
    """電源につながっているか。分からないときは、つながっていないとみなす。"""
    s = PowerStatus()
    return bool(ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))) and s.ac == 1


def should_run(con):
    """15分おきに起動されるので、動かさないときは記録も残さず終える。"""
    rest = get_meta(con, "rest_until")
    return (on_ac() and not get_meta(con, "halted")
            and not (rest and dt.datetime.now().isoformat() < rest)
            and con.execute("select 1 from queue where status='todo' limit 1").fetchone() is not None)


def run(con, limit):
    if get_meta(con, "halted"):
        log(f"前に止めたままなので動かさない：{get_meta(con, 'halted')}")
        return
    # 新しい日から順に取る（途中でやめても、直近の期間は使えるように）
    todo = con.execute("select venue, race_date, race_no from queue where status='todo' "
                       "order by race_date desc, venue, race_no" + (f" limit {int(limit)}" if limit else "")).fetchall()
    log(f"開始：残り {len(todo):,}")
    done = misses = net = 0
    pending = []                                  # 403 は、拒否でないと確かめるまで「なし」と決めない
    i = 0
    while i < len(todo):
        if not limit and not on_ac():
            log("電源が外れたので止める")
            break
        v, d, r = todo[i]
        try:
            body, lm = get(v, d, r)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            net += 1
            log(f"通信の失敗 {net}/{NET_ERRORS_MAX}：{e}")
            if net >= NET_ERRORS_MAX:
                until = dt.datetime.now() + dt.timedelta(minutes=REST_MINUTES)
                set_meta(con, "rest_until", until.isoformat(timespec="seconds"))
                break
            time.sleep(60)
            continue
        net = 0
        i += 1
        stamp = dt.datetime.now().isoformat(timespec="seconds")
        if body is None:
            pending.append((stamp, v, d, r))
            misses += 1
            if misses >= MISS_CHECK:
                confirm_misses(con, pending)
                pending, misses = [], 0
            continue
        misses = 0
        con.execute("update queue set status='ok', fetched_at=?, last_modified=?, body=? "
                    "where venue=? and race_date=? and race_no=?", (stamp, lm, body, v, d, r))
        con.commit()
        set_meta(con, "canary", f"{v},{d},{r}")
        done += 1
        if done % 500 == 0:
            log(f"{done:,} 件取得（{d} まで）")
    if pending and net == 0 and (limit or on_ac()):   # 確かめられないときは未取得のまま残す
        confirm_misses(con, pending)
    left = con.execute("select count(*) from queue where status='todo'").fetchone()[0]
    log(f"終了：今回 {done:,} 件、残り {left:,}")


def confirm_misses(con, pending):
    """前に取れたファイルがまだ取れるなら、403 は拒否ではなく「ファイルなし」。"""
    saved = get_meta(con, "canary")
    if not saved:
        raise Halt("1件も取れないうちに403が続いた")
    v, d, r = (int(x) if x.isdigit() else x for x in saved.split(","))
    if get(v, d, r)[0] is None:
        raise Halt(f"取れていたファイルも403になった（{v} {d} {r}R）")
    con.executemany("update queue set status='none', fetched_at=? where venue=? and race_date=? and race_no=?", pending)
    con.commit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--snapshot", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args()
    con = sqlite3.connect(DB, timeout=30)
    con.executescript(SCHEMA)
    if a.status:
        return status(con)
    with LOCK.open("w") as lock:                  # 二重起動を防ぐ（強制終了しても OS が鍵を外す）
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return log("ほかで動いているので何もしない")
        try:
            if a.init:
                init(con)
            elif a.snapshot:
                snapshot(con, a.snapshot)
            elif a.live:
                live(con)
            else:
                if not a.limit and not should_run(con):
                    return
                keep_awake(True)
                if not a.limit:
                    recheck(con)
                run(con, a.limit)
        except Halt as e:
            set_meta(con, "halted", f"{dt.datetime.now():%Y-%m-%d %H:%M} {e}")
            log(f"止めた：{e}")
        except Exception as e:                    # 画面なしで動くので、記録に残してから落とす
            log(f"エラー：{type(e).__name__} {e}")
            raise
        finally:
            keep_awake(False)


if __name__ == "__main__":
    main()
