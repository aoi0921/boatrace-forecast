"""大村の潮（サイトに載せる参考情報。予測には使わない。CLAUDE.md「大村の潮」、2026-12-15 ユーザー指示）。

潮は気象庁の推算潮位（佐世保 QD。前もって計算された予報値）から、大村は LAG_H 時間遅れとして計算する
（遅れは 2026-12-15 の実験で学習期間の大村から選んだ値。docs/experiments.md）。計算の部品は tide.py。
傾向の数字は、データバンクの過去の競走成績（前日まで・直近1年）から自分で数える。
"""
import json
import urllib.request
from datetime import date, datetime, timedelta

import pandas as pd

from . import config, tide

VENUE = 24          # 大村
LAG_H = 0.5         # 大村は佐世保より30分遅れとみなす
URL = "https://www.data.jma.go.jp/kaiyou/data/db/tide/suisan/txt/{y}/" + tide.STATION + ".txt"
TRY_LOG = tide.TIDE_DIR / "fetch_tried.json"  # 取りに行った日（1日1回まで）


def _path(year: int):
    return tide.TIDE_DIR / f"{tide.STATION}_{year}.txt"


def ensure_year(year: int) -> bool:
    """その年の潮位ファイルが無ければ、1日1回まで気象庁から取る（ファイル1つ・1回だけのアクセス）。あれば True。"""
    p = _path(year)
    if p.exists():
        return True
    tide.TIDE_DIR.mkdir(parents=True, exist_ok=True)
    tried = json.loads(TRY_LOG.read_text(encoding="utf-8")) if TRY_LOG.exists() else {}
    today = date.today().isoformat()
    if tried.get(str(year)) == today:
        return False
    tried[str(year)] = today
    TRY_LOG.write_text(json.dumps(tried), encoding="utf-8")
    try:
        req = urllib.request.Request(URL.format(y=year), headers={"User-Agent": "Mozilla/5.0 (personal boatrace forecast)"})
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read()
        if len(body) < 10000:
            return False
        p.write_bytes(body)
        return True
    except Exception:  # noqa: BLE001  取れなければ潮を出さないだけ
        return False


def _load():
    try:
        return tide.load()
    except FileNotFoundError:
        return None


def races(con, day: str) -> dict[int, dict]:
    """その日の大村の各レース（レース番号 → 締切予定時刻の潮の状態と、近い満潮・干潮の大村の時刻）。"""
    ensure_year(int(day[:4]))
    if date.fromisoformat(day).month == 12:
        ensure_year(int(day[:4]) + 1)  # 翌年分は公開されていれば取っておく
    rows = con.execute("SELECT race_no, deadline_time FROM races WHERE race_date=? AND venue_code=?", (day, VENUE)).fetchall()
    data = _load()
    if not rows or data is None:
        return {}
    hs, ev = data
    times = tide.deadline_times(pd.Series([day] * len(rows)), pd.Series([t for _, t in rows]))
    st = tide.at_times(times, hs, ev, LAG_H)
    evt = ev.assign(time=ev["time"] + pd.Timedelta(hours=LAG_H))  # 大村の時刻に直した満潮・干潮
    out = {}
    for i, (rno, _) in enumerate(rows):
        s = st.loc[i, "tide_state"]
        if pd.isna(s) or pd.isna(times[i]):
            continue
        near = evt.iloc[(evt["time"] - times[i]).abs().argsort()[:1]].iloc[0]
        out[int(rno)] = {"s": tide.STATE_NAMES[int(s)],
                         "ev": "満潮" if near["kind"] == 0 else "干潮", "at": near["time"].strftime("%H:%M")}
    return out


def stats(con, day: str) -> dict | None:
    """大村の直近1年（前日まで）の、潮の状態別の1コースの [レース数, 1着, 2着以内]。全体も。"""
    data = _load()
    if data is None:
        return None
    end = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
    start = (date.fromisoformat(day) - timedelta(days=365)).isoformat()
    df = pd.read_sql_query(
        "SELECT r.race_date, r.deadline_time, e.res_rank FROM races r JOIN entries e USING(race_id) "
        "WHERE r.venue_code=? AND r.res_status='成立' AND r.race_date BETWEEN ? AND ? AND e.res_course=1 "
        "AND (e.res_rank IS NOT NULL OR SUBSTR(TRIM(e.res_rank_text),1,1) IN ('F','L','S'))",
        con, params=(VENUE, start, end))
    if df.empty:
        return None
    hs, ev = data
    st = tide.at_times(tide.deadline_times(df["race_date"], df["deadline_time"]), hs, ev, LAG_H)["tide_state"]
    df["state"] = st.to_numpy()
    df = df[df["state"].notna()]

    def cnt(g):
        return [len(g), int((g["res_rank"] == 1).sum()), int(g["res_rank"].isin([1, 2]).sum())]
    return {"from": start, "to": end, "all": cnt(df),
            "states": [[tide.STATE_NAMES[k]] + cnt(df[df["state"] == k]) for k in range(4)]}


def attach(con, day: str) -> int:
    """site/data/<日付>.json の大村のレースに潮の状態（"tide"）を書き足す。書き足したレース数を返す。"""
    path = config.SITE_DIR / "data" / f"{day}.json"
    if not path.exists():
        return 0
    info = races(con, day)
    if not info:
        return 0
    st = stats(con, day)
    d = json.loads(path.read_text(encoding="utf-8"))
    n = 0
    for v in d["venues"]:
        if v["code"] != VENUE:
            continue
        if st:
            v["tide"] = st  # 潮の状態別の1コースの成績（場の傾向と各レースの一言に使う）
        for r in v["races"]:
            if r["no"] in info:
                r["tide"] = info[r["no"]]
                n += 1
    if n:
        path.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return n
