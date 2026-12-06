"""保存済みの直前情報HTML（data/raw/beforeinfo）を通信せずに解析し直す。
解析処理を直したとき（例: グレード判定の修正）に、DBへ反映するために使う。

例: uv run python scripts/reparse_beforeinfo_cache.py --start 2026-10-07 --end 2026-10-13
"""
import argparse
import gzip
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boatrace import config, db  # noqa: E402
from boatrace.parse_beforeinfo import parse_beforeinfo  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=date.fromisoformat, required=True)
    ap.add_argument("--end", type=date.fromisoformat, required=True)
    args = ap.parse_args()
    con = db.connect()
    n = 0
    for race_id, race_date, jcd, rno in con.execute(
        "SELECT race_id, race_date, venue_code, race_no FROM races WHERE race_date BETWEEN ? AND ?",
        (args.start.isoformat(), args.end.isoformat()),
    ).fetchall():
        path = config.RAW_DIR / "beforeinfo" / race_date.replace("-", "") / f"{jcd:02d}_{rno:02d}.html.gz"
        if not path.exists():
            continue
        parsed = parse_beforeinfo(gzip.decompress(path.read_bytes()).decode("utf-8", "replace"), rno)
        if not parsed:
            continue
        r = parsed["race"]
        con.execute(f"UPDATE races SET {','.join(f'{k}=?' for k in r)} WHERE race_id=?", [*r.values(), race_id])
        for boat, v in parsed["boats"].items():
            con.execute(f"UPDATE entries SET {','.join(f'{k}=?' for k in v)} WHERE race_id=? AND boat_no=?",
                        [*v.values(), race_id, boat])
        n += 1
    con.commit()
    print(f"reparsed {n} races")


if __name__ == "__main__":
    main()
