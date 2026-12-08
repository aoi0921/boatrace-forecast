"""反省ノートの記録を作り直し、site/data/reflection.json を書き出す（初回の取り込み・手直し用）。

ふだんは scripts/daily_update.py が、答え合わせした日の分を足して書き出す。

実行: .venv/Scripts/python.exe scripts/build_reflection.py [--start YYYY-MM-DD] [--end YYYY-MM-DD]
（省略時は昨日までの90日）
"""
import argparse
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boatrace import config, reflection  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    end = date.today() - timedelta(days=1)
    ap.add_argument("--start", default=(end - timedelta(days=89)).isoformat())
    ap.add_argument("--end", default=end.isoformat())
    a = ap.parse_args()
    con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    n = reflection.record_range(con, a.start, a.end)
    s = reflection.write_summary()
    print(f"記録 {a.start}〜{a.end}: {n:,}レース")
    for w in s["windows"]:
        print(f"\n直近{w['days']}日（{w['from']}〜{w['to']}、{w['races']:,}レース、{w['checked']}条件を確認）")
        for x in w["notes"]:
            print(f"  z={x['z']:+.1f} {x['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
