"""予測サイト用のデータ（site/data/*.json）を、手元の大きなデータバンクから作る（過去日の確認用）。
毎日の自動更新は scripts/daily_update.py が行う。

例: uv run python scripts/build_site_data.py --date 2026-11-06
"""
import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boatrace import config, predict, sitegen  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", action="append", required=True, help="YYYY-MM-DD（複数指定可）")
    args = ap.parse_args()
    con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    meta, _ = predict.load_models()
    for day in args.date:
        races = predict.predict_day(con, day)
        if not races:
            print(f"{day}: 対象レースなし")
            continue
        sitegen.write_day(day, races, meta)
        print(f"{day}: {len(races)}レース")
    sitegen.write_index(meta)


if __name__ == "__main__":
    main()
