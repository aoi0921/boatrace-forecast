"""公開後の答え合わせ：サイトに出した予測と、翌朝の競走成績（K）を突き合わせて記録する。

記録（state/track.csv）は1行＝1レース×1券種。払戻の金額や着順そのものは書かず、当たったかどうかだけを残す。
サイトには集計（的中率）だけを出す。
"""
import csv
import json
from datetime import date, timedelta

import numpy as np

from . import combos, config

TRACK_PATH = config.STATE_DIR / "track.csv"
FIELDS = ["date", "race_id", "bet_type", "recommended", "exhibition", "top1_hit", "top3_hit", "top10_hit",
          "rough", "ana_hit"]
ROUGH_LINE = 0.55  # 荒れそう＝本命が2着以内に入る確率がこれ未満（サイトの穴予想と同じ。scripts/eval_ana.py）
N_ANA = 3          # 穴の候補の数


def ana_of(p: dict, exhibition: bool) -> tuple[int, list[str]]:
    """サイトと同じ定義の穴予想。p＝券種→確率（欠場の組は0）。戻り値＝(荒れそうか 0/1, 本命の艇番)。
    本命＝3連単の確率を1着の艇ごとに足して最も大きい艇。"""
    win = np.zeros(6)
    for k, lab in enumerate(combos.BET_TYPES["sanrentan"][1]):
        win[int(lab[0]) - 1] += p["sanrentan"][k]
    fav = str(int(win.argmax()) + 1)
    top2 = sum(p["nirenpuku"][k] for k, lab in enumerate(combos.BET_TYPES["nirenpuku"][1]) if fav in lab.split("-"))
    return int(bool(exhibition) and top2 < ROUGH_LINE), fav


def ana_picks(probs: list[float], labels: list[str], fav: str) -> list[str]:
    """本命を含まない組のうち、確率が高い順の上位 N_ANA 組（確率0＝欠場の組は除く）。"""
    order = np.argsort(-np.array(probs), kind="stable")
    return [labels[k] for k in order if fav not in labels[k].split("-") and probs[k] > 0][:N_ANA]


def _read() -> list[dict]:
    if not TRACK_PATH.exists():
        return []
    with TRACK_PATH.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def record_day(con, day: str) -> int:
    """day のサイト予測（site/data/<day>.json）を成績と照合し、track.csv を更新する。記録したレース数を返す。"""
    pred_path = config.SITE_DIR / "data" / f"{day}.json"
    if not pred_path.exists():
        return 0
    pred = json.loads(pred_path.read_text(encoding="utf-8"))
    winners: dict[tuple[str, str], set[str]] = {}
    names = {name: bt for bt, (name, _) in combos.BET_TYPES.items()}
    for rid, bet, combo in con.execute(
        "SELECT p.race_id, p.bet_type, p.combo FROM payouts p JOIN races r USING(race_id) "
        f"WHERE p.bet_type IN ({','.join('?' * len(names))}) AND r.race_date=? AND r.res_status='成立'",
        (*names, day)):
        winners.setdefault((rid, names[bet]), set()).add(combo)
    rows = []
    for v in pred["venues"]:
        for r in v["races"]:
            rid = f"{day.replace('-', '')}_{v['code']:02d}_{r['no']:02d}"
            rough, fav = ana_of(r["p"], r["exhibition"])
            for bt, (_, labels) in combos.BET_TYPES.items():
                win = winners.get((rid, bt))
                if not win:  # 中止・不成立・返還は対象外
                    continue
                ranked = [labels[k] for k in np.argsort(-np.array(r["p"][bt]), kind="stable")]
                hit = lambda k: int(bool(set(ranked[:k]) & win))  # noqa: E731
                rows.append({"date": day, "race_id": rid, "bet_type": bt, "recommended": int(r["rec"][bt]),
                             "exhibition": int(r["exhibition"]), "top1_hit": hit(1), "top3_hit": hit(3),
                             "top10_hit": hit(10), "rough": rough,
                             "ana_hit": int(bool(set(ana_picks(r["p"][bt], labels, fav)) & win))})
    keep = [r for r in _read() if r["date"] != day]
    config.STATE_DIR.mkdir(parents=True, exist_ok=True)
    with TRACK_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(sorted(keep + rows, key=lambda r: (r["race_id"], r["bet_type"])))
    return len({r["race_id"] for r in rows})


def recorded_days() -> set[str]:
    return {r["date"] for r in _read()}


def _agg(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    rec = [r for r in rows if r["recommended"] == "1"]
    rate = lambda rs, k: sum(int(r[k]) for r in rs) / len(rs)  # noqa: E731
    return {"from": min(r["date"] for r in rows), "to": max(r["date"] for r in rows), "races": len(rows),
            "top1": rate(rows, "top1_hit"), "top10": rate(rows, "top10_hit"),
            "recommended": {"races": len(rec), "hit_rate": rate(rec, "top1_hit")} if rec else None,
            "ana": _agg_ana(rows)}


def _agg_ana(rows: list[dict]) -> dict | None:
    """穴の候補（本命を外した3組）のどれかが当たった割合。記録を始める前の行（空欄）は数えない。"""
    rows = [r for r in rows if r.get("ana_hit") not in (None, "")]
    if not rows:
        return None
    rough = [r for r in rows if r["rough"] == "1"]
    hit = lambda rs: sum(int(r["ana_hit"]) for r in rs) / len(rs)  # noqa: E731
    return {"races": len(rows), "hit_rate": hit(rows),
            "rough": {"races": len(rough), "hit_rate": hit(rough)} if rough else None}


def summary() -> dict | None:
    """券種 → 直近 LIVE_ROLLING_DAYS 日の集計。記録がなければ None。"""
    rows = _read()
    if not rows:
        return None
    last = max(date.fromisoformat(r["date"]) for r in rows)
    since = (last - timedelta(days=config.LIVE_ROLLING_DAYS - 1)).isoformat()
    return {bt: _agg([r for r in rows if r["bet_type"] == bt and r["date"] >= since]) for bt in combos.BET_TYPES}
