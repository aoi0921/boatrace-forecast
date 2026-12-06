"""サイト用 JSON（site/data/）の書き出し。

公開するのは自作モデルの予測値と的中率の集計だけ（選手名・出走表・オッズ・払戻は書かない）。
1レースの確率は、券種ごとに決まった並び（combos の LABELS 順）の数値の配列で持つ。
並べ替えと表記（1-2-3 など）はサイト側で行う（データを小さくするため）。
"""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

from . import combos, config, tracking

DATA_DIR = config.SITE_DIR / "data"
DIGITS = 5  # 確率の小数桁（3連単は 0.1% 未満の組も多いので細かめ）
BAR_SCALE = {"nirenpuku": 0.5, "sanrenpuku": 0.3, "sanrentan": 0.15}  # 確率バーが満タンになる確率（券種ごと共通）


def _race_entry(r: dict, meta: dict) -> dict:
    p = {bt: [round(float(x), DIGITS) for x in r["probs"][bt]] for bt in combos.BET_TYPES}
    # 推奨のしきい値は展示の情報がそろった状態で決めたもの。展示前の予測には推奨を付けない
    rec = {bt: bool(r["has_exhibition"] and max(r["probs"][bt]) >= meta["bet_types"][bt]["threshold"])
           for bt in combos.BET_TYPES}
    entry = {"no": r["race_no"], "exhibition": r["has_exhibition"], "rec": rec, "p": p}
    if r.get("scratched"):
        entry["scratched"] = r["scratched"]
    return entry


def write_day(day: str, races: list[dict], meta: dict) -> dict:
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
        v = venues.setdefault(r["venue_code"], {"code": r["venue_code"], "name": r["venue_name"], "races": []})
        v["races"].append(entry)
    for v in venues.values():
        v["races"].sort(key=lambda x: x["no"])
    now = datetime.now(ZoneInfo(config.TIMEZONE)).isoformat(timespec="minutes")[:16]
    payload = {"date": day, "generated_at": now, "venues": [venues[k] for k in sorted(venues)]}
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return payload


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
             "valid_range": meta["valid_range"], "bet_types": bets,
             # 全国24場（開催のない日も同じ順で並べるため）
             "venues": [{"code": c, "name": n} for c, n in sorted(config.VENUES.items())],
             "live_days": config.LIVE_ROLLING_DAYS}
    (DATA_DIR / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
