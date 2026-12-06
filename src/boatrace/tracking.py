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
FIELDS = ["date", "race_id", "bet_type", "recommended", "exhibition", "top1_hit", "top3_hit", "top10_hit"]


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
            for bt, (_, labels) in combos.BET_TYPES.items():
                win = winners.get((rid, bt))
                if not win:  # 中止・不成立・返還は対象外
                    continue
                ranked = [labels[k] for k in np.argsort(-np.array(r["p"][bt]), kind="stable")]
                hit = lambda k: int(bool(set(ranked[:k]) & win))  # noqa: E731
                rows.append({"date": day, "race_id": rid, "bet_type": bt, "recommended": int(r["rec"][bt]),
                             "exhibition": int(r["exhibition"]), "top1_hit": hit(1), "top3_hit": hit(3),
                             "top10_hit": hit(10)})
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
            "recommended": {"races": len(rec), "hit_rate": rate(rec, "top1_hit")} if rec else None}


def summary() -> dict | None:
    """券種 → 直近 LIVE_ROLLING_DAYS 日の集計。記録がなければ None。"""
    rows = _read()
    if not rows:
        return None
    last = max(date.fromisoformat(r["date"]) for r in rows)
    since = (last - timedelta(days=config.LIVE_ROLLING_DAYS - 1)).isoformat()
    return {bt: _agg([r for r in rows if r["bet_type"] == bt and r["date"] >= since]) for bt in combos.BET_TYPES}
