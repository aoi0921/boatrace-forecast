"""データ取得の実行口。

例:
  uv run python scripts/fetch.py --start 2026-10-07 --end 2026-11-06 --periods 2604
  uv run python scripts/fetch.py --start 2026-10-07 --end 2026-11-06 --beforeinfo
"""
import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from boatrace import db, pipeline  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=date.fromisoformat, required=True)
    ap.add_argument("--end", type=date.fromisoformat, required=True)
    ap.add_argument("--periods", nargs="*", default=[], help="選手期別成績 例: 2510 2604")
    ap.add_argument("--beforeinfo", action="store_true", help="直前情報ページも取得（1レース3秒）")
    args = ap.parse_args()

    con = db.connect()
    for code in args.periods:
        pipeline.load_racer_period(con, code)
        print(f"racer_period {code} done", flush=True)
    if not args.beforeinfo:
        for d in pipeline.daterange(args.start, args.end):
            pipeline.load_daily_files(con, d)
            print(f"daily {d} done", flush=True)
    else:
        pipeline.load_beforeinfo(con, args.start, args.end)
    con.close()


if __name__ == "__main__":
    main()
