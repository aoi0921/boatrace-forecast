"""サイトの「1着の艇ごとの展開」に使う、過去の集計表（site/tenkai.json）を作る。

中身は、1着になったコースごとの決まり手の割合（全国と場）と、決まり手ごとに2着に入ったコースの割合。
表示の参考だけに使い、予測の確率は変えない。レース中のコースは、本番の進入で数える。
使い方: python scripts/build_tenkai.py [終わりの日 YYYY-MM-DD] [データバンクの場所]
"""
import json
import sqlite3
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TECHS = ["逃げ", "差し", "まくり", "まくり差し", "抜き", "恵まれ"]
SHRINK = 100  # 場の件数が少ないとき、全国の割合を何回分混ぜるか（docs/experiments.md 2026-12-27）
# 1着の艇番ごとの、並び3つのどれかが当たった割合（1着が分かっている場合。2025-12-15〜2026-12-14 の検証）
HIT3 = [0.431, 0.458, 0.420, 0.362, 0.388, 0.392]


def main() -> None:
    end = sys.argv[1] if len(sys.argv) > 1 else "2026-12-14"
    db = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "boatrace.db"
    d = date.fromisoformat(end)
    start = d.replace(year=d.year - 3).isoformat()
    con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT r.race_id, r.venue_code, r.res_technique, e.res_rank, e.res_course FROM races r "
        "JOIN entries e USING(race_id) WHERE r.res_status='成立' AND r.race_date > ? AND r.race_date <= ? "
        "AND e.res_rank IN (1,2,3)", (start, end)).fetchall()
    con.close()
    races: dict[str, dict] = {}
    for rid, v, t, rank, course in rows:
        races.setdefault(rid, {"v": int(v), "t": t, "f": []})["f"].append((rank, course))
    nat = [[0] * 6 for _ in range(6)]
    ven = {v: [[0] * 6 for _ in range(6)] for v in range(1, 25)}
    second = [[[0] * 6 for _ in range(6)] for _ in range(6)]  # [1着コース][決まり手][2着コース]
    n = 0
    for r in races.values():
        f = sorted(r["f"], key=lambda x: x[0])
        if [x[0] for x in f] != [1, 2, 3] or any(not x[1] for x in f) or r["t"] not in TECHS:
            continue  # 同着・進入や決まり手が不明のレースは数えない
        a, b, t = int(f[0][1]) - 1, int(f[1][1]) - 1, TECHS.index(r["t"])
        nat[a][t] += 1
        ven[r["v"]][a][t] += 1
        second[a][t][b] += 1
        n += 1
    out = {"range": [start, end], "races": n, "techs": TECHS, "shrink": SHRINK, "hit3": HIT3,
           "nat": nat, "venues": ven, "second": second}
    (ROOT / "site" / "tenkai.json").write_text(
        json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{start}より後〜{end}  {n:,}レース")


if __name__ == "__main__":
    main()
