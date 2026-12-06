"""取得 → 解析 → データバンク保存 の流れ。どこで止めても再実行で続きから進む（取得済みファイルは再取得しない）。"""
import gzip
from datetime import date, timedelta

from . import config, db
from .http_client import fetch_to_file
from .lzh import read_single_text
from .parse_beforeinfo import parse_beforeinfo
from .parse_program import parse_program
from .parse_racer_period import parse_racer_period
from .parse_result import parse_result


def daterange(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def _fmt(day: date) -> dict:
    return {"yyyymm": day.strftime("%Y%m"), "yymmdd": day.strftime("%y%m%d")}


def load_program(con, day: date) -> bool:
    """番組表(B)を1日分取り込む。公開前なら False。"""
    fmt, ymd = _fmt(day), day.strftime("%Y%m%d")
    b_path = config.RAW_DIR / "B" / f"b{fmt['yymmdd']}.lzh"
    if not fetch_to_file(config.PROGRAM_LZH_URL.format(**fmt), b_path):
        db.log_fetch(con, "program", ymd, "not_found")
        con.commit()
        return False
    races, entries = parse_program(read_single_text(b_path), day.isoformat())
    db.upsert(con, "races", races, ("race_id",))
    db.upsert(con, "entries", entries, ("race_id", "boat_no"))
    db.log_fetch(con, "program", ymd, "ok", f"races={len(races)}")
    con.commit()
    return True


def load_result(con, day: date) -> bool:
    """競走成績(K)を1日分取り込む。公開前なら False。"""
    fmt, ymd = _fmt(day), day.strftime("%Y%m%d")
    k_path = config.RAW_DIR / "K" / f"k{fmt['yymmdd']}.lzh"
    if not fetch_to_file(config.RESULT_LZH_URL.format(**fmt), k_path):
        db.log_fetch(con, "result", ymd, "not_found")
        con.commit()
        return False
    races, entries, payouts = parse_result(read_single_text(k_path), day.isoformat())
    db.upsert(con, "races", races, ("race_id",))
    db.upsert(con, "entries", entries, ("race_id", "boat_no"))
    db.upsert(con, "payouts", payouts, ("race_id", "bet_type", "combo"))
    db.log_fetch(con, "result", ymd, "ok", f"races={len(races)}")
    con.commit()
    return True


def load_daily_files(con, day: date) -> None:
    """番組表(B)と競走成績(K)の一括ダウンロードを1日分取り込む。"""
    load_program(con, day)
    load_result(con, day)


def load_racer_period(con, period_code: str) -> None:
    """選手期別成績（半年ごと）を取り込む。period_code は YYMM（04 か 10）。"""
    path = config.RAW_DIR / "fan" / f"fan{period_code}.lzh"
    if not fetch_to_file(config.RACER_PERIOD_URL.format(yymm=period_code), path):
        db.log_fetch(con, "racer_period", period_code, "not_found")
        return
    rows = parse_racer_period(read_single_text(path), period_code)
    db.upsert(con, "racer_periods", rows, ("toban", "period_code"))
    db.log_fetch(con, "racer_period", period_code, "ok", f"racers={len(rows)}")
    con.commit()


def load_beforeinfo(con, start: date, end: date, progress_every: int = 50,
                    newest_first: bool = False, skip_done: bool = False) -> None:
    """直前情報ページを1レースずつ取得（3秒間隔）。HTMLは gzip で保存し再取得しない。
    newest_first=True なら新しい日付から取る（検証に使う直近1年を先に揃えるため）。
    skip_done=True なら取得・解析済み（fetch_log が ok/not_found）のレースを飛ばす。
    常駐取得の再起動のたびに保存済み十数万件を読み直して何時間も無駄にするのを防ぐ。"""
    order = "DESC" if newest_first else "ASC"
    done_filter = (
        "AND NOT EXISTS (SELECT 1 FROM fetch_log f WHERE f.source='beforeinfo' "
        "AND f.key=races.race_id AND f.status IN ('ok','not_found')) " if skip_done else ""
    )
    targets = con.execute(
        "SELECT race_id, race_date, venue_code, race_no FROM races "
        "WHERE race_date BETWEEN ? AND ? AND IFNULL(res_status, '') != '中止' "
        f"{done_filter}ORDER BY race_date {order}, venue_code, race_no",
        (start.isoformat(), end.isoformat()),
    ).fetchall()
    for i, (race_id, race_date, jcd, rno) in enumerate(targets, start=1):
        ymd = race_date.replace("-", "")
        path = config.RAW_DIR / "beforeinfo" / ymd / f"{jcd:02d}_{rno:02d}.html.gz"
        if not path.exists():
            tmp = path.with_suffix("")  # 一旦 .html で受けて gzip 化
            url = config.BEFOREINFO_URL.format(rno=rno, jcd=jcd, yyyymmdd=ymd)
            if not fetch_to_file(url, tmp):
                db.log_fetch(con, "beforeinfo", race_id, "not_found")
                continue
            path.write_bytes(gzip.compress(tmp.read_bytes()))
            tmp.unlink()
        html = gzip.decompress(path.read_bytes()).decode("utf-8", errors="replace")
        parsed = parse_beforeinfo(html, rno)
        if not parsed:
            db.log_fetch(con, "beforeinfo", race_id, "parse_error")
            continue
        db.upsert(con, "races", [{"race_id": race_id, "race_date": race_date, "venue_code": jcd,
                                  "race_no": rno, **parsed["race"]}], ("race_id",))
        boats = [{"race_id": race_id, "boat_no": b, **v} for b, v in parsed["boats"].items()
                 if con.execute("SELECT 1 FROM entries WHERE race_id=? AND boat_no=?", (race_id, b)).fetchone()]
        # entries に無い艇（欠場など）は toban 不明のため更新しない
        for row in boats:
            cols = [c for c in row if c not in ("race_id", "boat_no")]
            con.execute(f"UPDATE entries SET {','.join(f'{c}=?' for c in cols)} WHERE race_id=? AND boat_no=?",
                        [row[c] for c in cols] + [race_id, row["boat_no"]])
        db.log_fetch(con, "beforeinfo", race_id, "ok")
        if i % progress_every == 0:
            con.commit()
            print(f"beforeinfo {i}/{len(targets)} {race_id}", flush=True)
    con.commit()
