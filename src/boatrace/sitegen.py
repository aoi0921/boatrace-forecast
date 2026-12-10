"""サイト用 JSON（site/data/）の書き出し。

公開するのは自作モデルの予測値と的中率の集計、選手名・級別、答え合わせ後の正解の組み合わせだけ
（勝率などの出走表の項目・オッズ・払戻は書かない。2026-12-07 選手名・級別と正解を追加）。
1レースの確率は、券種ごとに決まった並び（combos の LABELS 順）の数値の配列で持つ。
並べ替えと表記（1-2-3 など）はサイト側で行う（データを小さくするため）。
"""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

from . import combos, config, review, tracking

DATA_DIR = config.SITE_DIR / "data"
DIGITS = 5  # 確率の小数桁（3連単は 0.1% 未満の組も多いので細かめ）
BAR_SCALE = {"nirenpuku": 0.5, "sanrenpuku": 0.3, "sanrentan": 0.15}  # 確率バーが満タンになる確率（券種ごと共通）


def deadlines(con, day: str) -> dict[tuple[int, int], str]:
    """(場コード, レース番号) → 締切予定時刻 'HH:MM'（番組表の予定。遅れは反映しない）。"""
    return {(jcd, rno): t[:5] for jcd, rno, t in con.execute(
        "SELECT venue_code, race_no, deadline_time FROM races WHERE race_date=?", (day,)) if t}


def racers(con, day: str) -> dict[tuple[int, int], list[dict]]:
    """(場コード, レース番号) → 1〜6号艇の選手名・級別・登録番号(t)・モーター番号(m)。番組表（レース前に公開）の情報だけを使う。
    登録番号とモーター番号は、選手の成績（site/data/racers/）を引くための鍵。"""
    out: dict[tuple[int, int], list[dict]] = {}
    for jcd, rno, boat, name, cls, toban, motor in con.execute(
            "SELECT r.venue_code, r.race_no, e.boat_no, e.racer_name, e.racer_class, e.toban, e.motor_no FROM entries e "
            "JOIN races r USING(race_id) WHERE r.race_date=? ORDER BY e.boat_no", (day,)):
        lst = out.setdefault((jcd, rno), [{"n": "", "c": ""} for _ in range(6)])
        if 1 <= boat <= 6:
            lst[boat - 1] = {"n": (name or "").replace("　", "").strip(), "c": cls or "",
                             "t": int(toban) if toban else None, "m": int(motor) if motor else None}
    return out


def _attach_review_from_k(con, rid: str, r: dict) -> None:
    """一括ダウンロードの成績（K）から着順・決まり手・所感を書き足す（翌日以降の答え合わせ用）。"""
    rows = con.execute("SELECT boat_no, res_rank, res_course, res_st FROM entries WHERE race_id=?", (rid,)).fetchall()
    fin = [b for b, rank, _, _ in sorted((x for x in rows if x[1]), key=lambda x: x[1])]
    if not fin:
        return
    tech, wind = con.execute("SELECT res_technique, res_wind_speed_m FROM races WHERE race_id=?", (rid,)).fetchone()
    course_of = {b: c for b, _, c, _ in rows if c}
    st_map = {b: x for b, _, _, x in rows if x is not None}
    r["fin"], r["kt"] = fin, tech
    r["note"] = review.make_review(fin, tech, course_of, st_map, _exhibit(con, rid), wind, r["p"])


def attach_results(con, day: str) -> int:
    """答え合わせが済んだ日の予測ファイルに、正解の組み合わせを書き足す（予測の数値は変えない）。
    res = 券種 → 正解の組の番号（LABELS 順の位置。同着なら複数）。中止などで正解がない券種は書かない。
    書き足したレース数を返す。"""
    path = DATA_DIR / f"{day}.json"
    if not path.exists():
        return 0
    names = {name: bt for bt, (name, _) in combos.BET_TYPES.items()}
    pos = {bt: {lab: i for i, lab in enumerate(labels)} for bt, (_, labels) in combos.BET_TYPES.items()}
    win: dict[str, dict[str, list[int]]] = {}
    for rid, bet, combo in con.execute(
            "SELECT p.race_id, p.bet_type, p.combo FROM payouts p JOIN races r USING(race_id) "
            f"WHERE p.bet_type IN ({','.join('?' * len(names))}) AND r.race_date=?", (*names, day)):
        bt = names[bet]
        if combo in pos[bt]:
            win.setdefault(rid, {}).setdefault(bt, []).append(pos[bt][combo])
    status = dict(con.execute("SELECT race_id, res_status FROM races WHERE race_date=?", (day,)).fetchall())
    payload = json.loads(path.read_text(encoding="utf-8"))
    n = 0
    for v in payload["venues"]:
        for r in v["races"]:
            rid = f"{day.replace('-', '')}_{v['code']:02d}_{r['no']:02d}"
            if status.get(rid) is None:
                continue  # 成績がまだ無い
            r["res"] = {bt: sorted(ix) for bt, ix in win.get(rid, {}).items()}
            if status[rid] == "中止":
                r["void"] = True
            else:
                _attach_review_from_k(con, rid, r)
            n += 1
    payload["results"] = True
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return n


def _res_index(finish: list[int]) -> dict[str, list[int]]:
    """着順（艇番）→ 券種ごとの正解の組の位置（LABELS 順）。"""
    out = {}
    for bt, (_, labels) in combos.BET_TYPES.items():
        k = 2 if bt == "nirenpuku" else 3
        if len(finish) < k:
            continue
        top = finish[:k] if bt == "sanrentan" else sorted(finish[:k])
        lab = "-".join(map(str, top))
        if lab in labels:
            out[bt] = [labels.index(lab)]
    return out


def _exhibit(con, race_id: str) -> dict[int, float]:
    return dict(con.execute("SELECT boat_no, exhibition_time FROM entries WHERE race_id=? "
                            "AND exhibition_time IS NOT NULL", (race_id,)).fetchall())


def attach_live_results(con, day: str) -> int:
    """当日の結果ページ（live_results）から、終わったレースに結果・決まり手・所感を書き足す。
    予測の数値は変えない。書き足したレース数を返す。"""
    path = DATA_DIR / f"{day}.json"
    if not path.exists():
        return 0
    live = {row[0]: row for row in con.execute(
        "SELECT l.race_id, l.status, l.finish, l.technique, l.courses, l.st, l.wind_speed_m FROM live_results l "
        "JOIN races r USING(race_id) WHERE r.race_date=?", (day,))}
    if not live:
        return 0
    payload = json.loads(path.read_text(encoding="utf-8"))
    n = 0
    for v in payload["venues"]:
        for r in v["races"]:
            rid = f"{day.replace('-', '')}_{v['code']:02d}_{r['no']:02d}"
            row = live.get(rid)
            if not row:
                continue
            _, status, finish, tech, courses, st, wind = row
            if status == "void":
                r["res"], r["void"] = {}, True
                n += 1
                continue
            fin = [int(b) for b in finish.split(",") if b]
            course_of = {int(b): int(c) for c, b in json.loads(courses or "{}").items()}
            st_map = {int(b): x for b, x in json.loads(st or "{}").items()}
            r["res"] = _res_index(fin)
            r["fin"], r["kt"] = fin, tech
            r["note"] = review.make_review(fin, tech, course_of, st_map, _exhibit(con, rid), wind, r["p"])
            n += 1
    payload["live_results"] = True
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return n


def _race_entry(r: dict, meta: dict) -> dict:
    p = {bt: [round(float(x), DIGITS) for x in r["probs"][bt]] for bt in combos.BET_TYPES}
    # 推奨のしきい値は展示の情報がそろった状態で決めたもの。展示前の予測には推奨を付けない
    rec = {bt: bool(r["has_exhibition"] and max(r["probs"][bt]) >= meta["bet_types"][bt]["threshold"])
           for bt in combos.BET_TYPES}
    entry = {"no": r["race_no"], "exhibition": r["has_exhibition"], "rec": rec, "p": p}
    if r.get("scratched"):
        entry["scratched"] = r["scratched"]
    if r.get("facts"):
        entry["f"] = r["facts"]  # 予想AI用：艇ごとのレース内順位（数値そのものは載せない）
    return entry


def write_day(day: str, races: list[dict], meta: dict, boats: dict | None = None,
              times: dict | None = None, now_hm: str | None = None) -> dict:
    """1日分の予測を書き出す。展示後の予測が既にあるレースは、展示前の予測で上書きしない
    （作業用データが消えて展示情報を取り直せなかった場合でも、良い方の予測を残す）。"""
    path = DATA_DIR / f"{day}.json"
    old = {}
    if path.exists():
        prev = json.loads(path.read_text(encoding="utf-8"))
        old = {(v["code"], r["no"]): r for v in prev["venues"] for r in v["races"]}
    venues: dict[int, dict] = {}
    for r in races:
        entry = _race_entry(r, meta)
        before = old.get((r["venue_code"], r["race_no"]))
        if before and before["exhibition"] and not entry["exhibition"] and not entry.get("scratched"):
            entry = before
        # 締切を過ぎたレースの予測は、締切時点のものに固定して後から書き換えない（後出しにしない）
        t = (times or {}).get((r["venue_code"], r["race_no"]))
        if before and t and now_hm and t <= now_hm:
            entry = before
        if boats and (r["venue_code"], r["race_no"]) in boats:
            entry["boats"] = boats[(r["venue_code"], r["race_no"])]
        if times and (r["venue_code"], r["race_no"]) in times:
            entry["t"] = times[(r["venue_code"], r["race_no"])]
        v = venues.setdefault(r["venue_code"], {"code": r["venue_code"], "name": r["venue_name"], "races": []})
        v["races"].append(entry)
    for v in venues.values():
        v["races"].sort(key=lambda x: x["no"])
    now = datetime.now(ZoneInfo(config.TIMEZONE)).isoformat(timespec="minutes")[:16]
    payload = {"date": day, "generated_at": now, "venues": [venues[k] for k in sorted(venues)]}
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return payload


def _ana_summary() -> dict | None:
    """穴予想の検証結果（models/ana_valid.json）から、サイトに載せる数字だけを取り出す（回収率は載せない）。"""
    path = config.MODEL_DIR / "ana_valid.json"
    if not path.exists():
        return None
    v = json.loads(path.read_text(encoding="utf-8"))
    keep = ("races", "nofav", "ana_hit")
    return {"rough_line": v["rough_line"], "n_ana": v["n_ana"], "rough_share": v["rough_share"],
            "bet_types": {bt: {scope: {k: x[k] for k in keep} for scope, x in d.items()}
                          for bt, d in v["bet_types"].items()}}


def _rank_calib() -> dict | None:
    """予測順位ごとの実際の的中率（models/rank_calib.json。予想AIの「過去1年の実績」）。"""
    path = config.MODEL_DIR / "rank_calib.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_index(meta: dict) -> None:
    """日付一覧と、券種ごとの成績の集計（検証期間の結果＋公開後の答え合わせ）を書き出す。"""
    live = tracking.summary()
    bets = []
    for bt, (name, labels) in combos.BET_TYPES.items():
        m = meta["bet_types"][bt]
        v = m["valid"]
        bets.append({"key": bt, "name": name, "count": len(labels), "threshold": m["threshold"],
                     "bar_scale": BAR_SCALE[bt], "valid": {"races": v["n"], "top1": v["top1"], "top3": v["top3"],
                                                            "top10": v["top10"], "baseline": v["baseline"]},
                     "recommended": m["recommended_valid"], "live": (live or {}).get(bt)})
    index = {"dates": sorted(p.stem for p in DATA_DIR.glob("????-??-??.json")),
             "ana": _ana_summary(),
             "rank_calib": _rank_calib(),
             "valid_range": meta["valid_range"], "bet_types": bets,
             # 全国24場（開催のない日も同じ順で並べるため）
             "venues": [{"code": c, "name": n} for c, n in sorted(config.VENUES.items())],
             "live_days": config.LIVE_ROLLING_DAYS}
    (DATA_DIR / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
