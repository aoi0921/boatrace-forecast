"""データバンクの充足状況（レース数・列ごとの欠損率）を表示する。"""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boatrace import config  # noqa: E402


def main() -> None:
    con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    q = lambda s: con.execute(s).fetchall()  # noqa: E731
    print("期間・件数:", q("SELECT MIN(race_date), MAX(race_date), COUNT(DISTINCT race_date), COUNT(*) FROM races"))
    print("レース状態:", q("SELECT res_status, COUNT(*) FROM races GROUP BY 1"))
    print("グレード:", q("SELECT grade, COUNT(*) FROM races GROUP BY 1"))
    print("気象のレース前判定:", q("SELECT bi_weather_is_prerace, COUNT(*) FROM races GROUP BY 1"))

    valid = "res_status = '成立'"
    for table, where in (("races", valid), ("entries", f"race_id IN (SELECT race_id FROM races WHERE {valid})")):
        cols = [r[1] for r in q(f"PRAGMA table_info({table})")]
        total = q(f"SELECT COUNT(*) FROM {table} WHERE {where}")[0][0]
        print(f"\n[{table}] 成立レース対象 {total} 行 — 欠損(NULL)率")
        for c in cols:
            n = q(f"SELECT COUNT(*) FROM {table} WHERE {where} AND {c} IS NULL")[0][0]
            if n:
                print(f"  {c:28s} {n:6d}  {n / total:6.1%}")
    print("\n選手期別成績:", q("SELECT period_code, available_from, COUNT(*) FROM racer_periods GROUP BY 1"))
    print("期別成績が結合できない出走:", q(
        "SELECT COUNT(*) FROM entries e JOIN races r USING(race_id) WHERE NOT EXISTS ("
        " SELECT 1 FROM racer_periods p WHERE p.toban = e.toban AND p.available_from <= r.race_date)"))


if __name__ == "__main__":
    main()
