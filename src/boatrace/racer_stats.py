"""選手の成績（サイトで選手名をタップすると開く欄。2026-12-10 ユーザー指示。CLAUDE.md「選手の成績」）。

公式の出走表の数字（全国勝率・モーター2連率など）は使わず、データバンクの過去の競走成績から自分で数える。
数え方は「直近の調子」（form.load_history）と同じ：
  欠場は出走に数えない／フライング・出遅れ・失格は出走に数え、1着・2着以内には入れない／平均STは res_st>0 の走だけ。
期間：選手は直近1年（前日まで）、モーターは同じ場・同じ番号の直近90日（年1回ほどの入れ替え前の成績が混ざりにくいように）。

書き出し：site/data/racers/<日付>.json（その日に走る選手とモーターの分だけ）
  {"date", "from", "to", "m_from",
   "racers": {登録番号: {"s": [出走, 1着, 2着以内, 平均ST], "c": [[出走, 1着, 2着以内] × コース1〜6],
                         "v": [出走, 1着, 2着以内]（その日の場）, "l10": ["1","3","F",…]（新しい順）,
                         "la": "13F2…"（直近1年の全着順を1文字ずつ、新しい順）,
                         "cf": [[1着,2着,…,6着,失格など] × コース1〜6]（コース別の着順の回数）,
                         "vs": {場コード: [出走, 1着, 2着以内]}（場ごと＝レース場との相性）}},
   "motors": {"場コード-番号": [出走, 2着以内]},
   "venues": {場コード: {"c": [[出走,1着,2着以内] × コース1〜6], "k": {級別: [[出走,1着,2着以内] × コース1〜6]}}},
   "nation": {"c": …, "k": …}（全国。形は venues と同じ）, "vn": {場コード: 場の名前}}
venues はその日に開催の場だけ。
場の傾向（venues / nation）の級別は番組表の級別（レース前に分かる）、コースは実際の進入コース。
"""
import json
from datetime import date, timedelta

from . import config, form

OUT_DIR = config.SITE_DIR / "data" / "racers"
RACER_DAYS, MOTOR_DAYS = 365, 90
LAST_N = 10
VER = 3  # 書き出す形を変えたら上げる（古い形のファイルを作り直すため）
CLASSES = ("A1", "A2", "B1", "B2")


def _today_entries(con, day: str) -> list[tuple]:
    return con.execute(
        "SELECT e.toban, r.venue_code, e.motor_no FROM entries e JOIN races r USING(race_id) "
        "WHERE r.race_date=? AND e.toban IS NOT NULL", (day,)).fetchall()


def build(con, day: str) -> dict:
    d = date.fromisoformat(day)
    end = (d - timedelta(days=1)).isoformat()
    r_from = (d - timedelta(days=RACER_DAYS)).isoformat()
    m_from = (d - timedelta(days=MOTOR_DAYS)).isoformat()
    today = _today_entries(con, day)
    tobans = {t for t, _, _ in today}
    venue_of = {t: v for t, v, _ in today}
    motors = {(v, m) for _, v, m in today if m is not None}

    h = form.load_history(con, end)
    h = h[(h["race_date"] >= r_from) & (h["toban"].isin(tobans) | (h["race_date"] >= m_from))]

    racers = {}
    hr = h[h["toban"].isin(tobans)]
    for t, g in hr.groupby("toban"):
        s = g[g["started"] == 1]
        st = round(float(g["st_sum"].sum() / g["st_n"].sum()), 2) if g["st_n"].sum() else None
        course = []
        for c in range(1, 7):
            x = s[s["res_course"] == c]
            course.append([len(x), int(x["win"].sum()), int(x["top2"].sum())])
        v = s[s["venue_code"] == venue_of.get(t)]
        last = g.sort_values(["race_date", "race_no"], ascending=False)
        last = last[last["started"] == 1]
        allm = [str(int(x.res_rank)) if x.fin else (str(x.res_rank_text or "").strip()[:1] or "?")
                for x in last.itertuples()]
        marks = allm[:LAST_N]
        cf = []
        for c in range(1, 7):
            x = s[s["res_course"] == c]
            cf.append([int((x["res_rank"] == k).sum()) for k in range(1, 7)] + [int((x["fin"] == 0).sum())])
        vs = {str(int(vc)): [len(x), int(x["win"].sum()), int(x["top2"].sum())] for vc, x in s.groupby("venue_code")}
        racers[str(int(t))] = {"s": [len(s), int(s["win"].sum()), int(s["top2"].sum()), st], "c": course,
                               "v": [len(v), int(v["win"].sum()), int(v["top2"].sum())], "l10": marks,
                               "la": "".join(allm), "cf": cf, "vs": vs}

    out_m = {}
    hm = h[(h["race_date"] >= m_from) & (h["started"] == 1)]
    for (vc, mn), g in hm.groupby(["venue_code", "motor_no"]):
        if (vc, mn) in motors:
            out_m[f"{int(vc)}-{int(mn)}"] = [len(g), int(g["top2"].sum())]
    venues, nation = _venue_stats(con, r_from, end)
    venues = {k: v for k, v in venues.items() if int(k) in set(venue_of.values())}  # その日に開催の場だけ
    names = {str(int(c)): (nm or "").replace("　", "").strip() for c, nm in con.execute(
        "SELECT venue_code, MAX(venue_name) FROM races WHERE race_date >= ? GROUP BY 1", (r_from,))}
    return {"ver": VER, "date": day, "from": r_from, "to": end, "m_from": m_from, "racers": racers, "motors": out_m,
            "venues": venues, "nation": nation, "vn": names}


def _venue_stats(con, start: str, end: str) -> tuple[dict, dict]:
    """場ごと・全国の、進入コース別と級別×進入コース別の [出走, 1着, 2着以内]。数え方は選手の成績と同じ。"""
    rows = con.execute(
        "SELECT r.venue_code, e.res_course, e.racer_class, COUNT(*), SUM(e.res_rank=1), SUM(e.res_rank IN (1,2)) "
        "FROM entries e JOIN races r USING(race_id) WHERE r.res_status='成立' AND r.race_date BETWEEN ? AND ? "
        "AND e.res_course BETWEEN 1 AND 6 AND (e.res_rank IS NOT NULL OR SUBSTR(TRIM(e.res_rank_text),1,1) IN ('F','L','S')) "
        "GROUP BY 1,2,3", (start, end)).fetchall()

    def empty():
        return {"c": [[0, 0, 0] for _ in range(6)], "k": {k: [[0, 0, 0] for _ in range(6)] for k in CLASSES}}
    venues: dict[str, dict] = {}
    nation = empty()
    for vc, c, k, n, w, t2 in rows:
        for tgt in (venues.setdefault(str(int(vc)), empty()), nation):
            cell = tgt["c"][c - 1]
            cell[0] += n; cell[1] += w or 0; cell[2] += t2 or 0
            if k in CLASSES:
                cell = tgt["k"][k][c - 1]
                cell[0] += n; cell[1] += w or 0; cell[2] += t2 or 0
    return venues, nation


def write(con, day: str) -> bool:
    """その日の選手の成績を書き出す。出走表が変わっていなければ作り直さない。書いたら True。"""
    path = OUT_DIR / f"{day}.json"
    today = _today_entries(con, day)
    if not today:
        return False
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("ver") == VER and set(old["racers"]) >= {str(int(t)) for t, _, _ in today}:
            return False
    data = build(con, day)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return True
