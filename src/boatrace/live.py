"""当日の自動更新で使う取得処理（番組表・期別成績・締切が近いレースの直前情報）。

公式サイトへの配慮:
- 直前情報ページは「締切の LIVE_WINDOW_BEFORE_MIN 分前〜AFTER_MIN 分後」で、まだ展示が入っていないレースだけ取りに行く。
  1回の実行で数件〜20件程度、アクセス間隔は従来どおり3秒。
- 番組表・成績・期別成績は一括ダウンロードを使い、取得済みなら再取得しない。
- 当日の結果ページは締切の RESULT_WAIT_MIN 分後から、まだ結果を取れていないレースだけ1回ずつ取りに行く
  （1回の実行で RESULT_MAX_PER_RUN 件まで）。結果は live_results に分けて保存し、予測の特徴量には使わない。
"""
import gzip
import json
from datetime import date, datetime, timedelta

from . import config, db
from .http_client import fetch_to_file
from .parse_beforeinfo import parse_beforeinfo
from .parse_raceresult import parse_raceresult
from .pipeline import load_racer_period


def period_codes_for(day: date) -> list[str]:
    """その日に使える期別成績の期コード（新しい順に2つ）。
    YY04 は同年7/1から、YY10 は翌年1/1から使える（available_from と同じ決まり）。"""
    yy = day.year % 100
    current = f"{yy:02d}04" if day.month >= 7 else f"{(yy - 1) % 100:02d}10"
    previous = f"{(yy - 1) % 100:02d}10" if current.endswith("04") else f"{(yy - 1) % 100:02d}04"
    return [current, previous]


def ensure_racer_periods(con, day: date) -> None:
    have = {r[0] for r in con.execute("SELECT key FROM fetch_log WHERE source='racer_period' AND status='ok'")}
    for code in period_codes_for(day):
        if code not in have:
            load_racer_period(con, code)


def _exhibited(con, race_id: str) -> bool:
    n = con.execute("SELECT COUNT(*) FROM entries WHERE race_id=? AND exhibition_time IS NOT NULL",
                    (race_id,)).fetchone()[0]
    return n >= 5  # 欠場が1艇あっても展示済みとみなす


def refresh_beforeinfo(con, day: date, now: datetime) -> int:
    """締切が近く、まだ展示が入っていないレースの直前情報を取り直す。更新したレース数を返す。"""
    lo = (now - timedelta(minutes=config.LIVE_WINDOW_AFTER_MIN)).strftime("%H:%M")
    hi = (now + timedelta(minutes=config.LIVE_WINDOW_BEFORE_MIN)).strftime("%H:%M")
    rows = con.execute(
        "SELECT race_id, venue_code, race_no FROM races WHERE race_date=? AND deadline_time BETWEEN ? AND ? "
        "AND IFNULL(res_status,'') != '中止' ORDER BY deadline_time", (day.isoformat(), lo, hi)).fetchall()
    updated = 0
    for race_id, jcd, rno in rows:
        if _exhibited(con, race_id):
            continue
        ymd = day.strftime("%Y%m%d")
        path = config.RAW_DIR / "beforeinfo" / ymd / f"{jcd:02d}_{rno:02d}.html.gz"
        tmp = path.with_suffix("")
        if tmp.exists():
            tmp.unlink()
        # 展示前に取ったページは古いので、毎回取り直す（キャッシュを使わない）
        if not fetch_to_file(config.BEFOREINFO_URL.format(rno=rno, jcd=jcd, yyyymmdd=ymd), tmp):
            continue
        path.write_bytes(gzip.compress(tmp.read_bytes()))
        tmp.unlink()
        parsed = parse_beforeinfo(gzip.decompress(path.read_bytes()).decode("utf-8", "replace"), rno)
        if not parsed:
            continue
        r = parsed["race"]
        con.execute(f"UPDATE races SET {','.join(f'{k}=?' for k in r)} WHERE race_id=?", [*r.values(), race_id])
        for boat, v in parsed["boats"].items():
            v = {k: val for k, val in v.items() if val is not None}  # 空欄で既存の値を消さない
            if v:
                con.execute(f"UPDATE entries SET {','.join(f'{k}=?' for k in v)} WHERE race_id=? AND boat_no=?",
                            [*v.values(), race_id, boat])
        db.log_fetch(con, "beforeinfo_live", race_id, "ok" if _exhibited(con, race_id) else "pre_exhibition")
        updated += 1
    con.commit()
    return updated


def refresh_results(con, day: date, now: datetime) -> int:
    """締切から少し経ち、まだ結果を取れていない当日のレースの結果ページを取りに行く。取れたレース数を返す。"""
    hi = (now - timedelta(minutes=config.RESULT_WAIT_MIN)).strftime("%H:%M")
    lo = "00:00"  # その日のレースはすべて対象（PCが止まっていた後も取り戻す。1回の件数は上限で抑える）
    if (now - timedelta(minutes=config.RESULT_WAIT_MIN)).date() != now.date():
        return 0  # 日付をまたぐ直後は何もしない
    rows = con.execute(
        "SELECT r.race_id, r.venue_code, r.race_no FROM races r LEFT JOIN live_results l USING(race_id) "
        "WHERE r.race_date=? AND r.deadline_time BETWEEN ? AND ? AND l.race_id IS NULL "
        "ORDER BY r.deadline_time LIMIT ?", (day.isoformat(), lo, hi, config.RESULT_MAX_PER_RUN)).fetchall()
    ymd = day.strftime("%Y%m%d")
    got = 0
    for race_id, jcd, rno in rows:
        path = config.RAW_DIR / "raceresult" / ymd / f"{jcd:02d}_{rno:02d}.html"
        if path.exists():
            path.unlink()  # 掲載前に取ったページは使わない
        if not fetch_to_file(config.RESULT_URL.format(rno=rno, jcd=jcd, yyyymmdd=ymd), path):
            continue
        res = parse_raceresult(path.read_text(encoding="utf-8", errors="replace"))
        if res is None:
            path.unlink()
            continue  # まだ掲載されていない。次の回で取り直す
        con.execute(
            "INSERT OR REPLACE INTO live_results VALUES (?,?,?,?,?,?,?,?,?,?)",
            (race_id, res["status"], ",".join(map(str, res["finish"])), res["technique"],
             json.dumps(res["courses"]), json.dumps(res["st"]), res["wind_speed_m"], res["wave_cm"],
             res["weather"], datetime.now().isoformat(timespec="seconds")))
        got += 1
    con.commit()
    return got
