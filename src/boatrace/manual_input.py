"""manual_input.csv（手入力）を読み、予測の前にデータバンクへ反映する。

1行＝1つの訂正。列: date, venue_code, race_no, boat_no, item, value
- item に使えるもの:
    exhibition_time（展示タイム）, bi_tilt（チルト角）, bi_exhibit_course（展示の進入コース）,
    bi_exhibit_st（展示のST。フライングは負の値）, bi_weight_kg（体重）, scratched（欠場。value=1）
- 自動取得できなかった値の補完や、欠場の反映に使う。ファイルは消さなくてよい（毎回同じ結果になる）。
- 結果（着順など）は入力できない（予測にレース後の情報を混ぜないため）。
"""
import csv
from dataclasses import dataclass

from . import config

NUMERIC_ITEMS = {"exhibition_time", "bi_tilt", "bi_exhibit_course", "bi_exhibit_st", "bi_weight_kg"}
ITEMS = NUMERIC_ITEMS | {"scratched"}


@dataclass
class ManualResult:
    applied: int
    errors: list[str]
    scratched: dict[str, set[int]]  # race_id → 欠場の艇番


def apply(con, day: str) -> ManualResult:
    """day（YYYY-MM-DD）の行だけ反映する。おかしな行は飛ばして errors に理由を残す。"""
    res = ManualResult(0, [], {})
    if not config.MANUAL_INPUT_PATH.exists():
        return res
    with config.MANUAL_INPUT_PATH.open(encoding="utf-8-sig", newline="") as f:
        for n, row in enumerate(csv.DictReader(f), start=2):
            if (row.get("date") or "").strip() != day:
                continue
            try:
                vc, rno, boat = int(row["venue_code"]), int(row["race_no"]), int(row["boat_no"])
                item, value = row["item"].strip(), row["value"].strip()
                if item not in ITEMS or not 1 <= boat <= 6 or not 1 <= vc <= 24 or not 1 <= rno <= 12:
                    raise ValueError("項目名または番号が範囲外")
                race_id = f"{day.replace('-', '')}_{vc:02d}_{rno:02d}"
                if item == "scratched":
                    if value == "1":
                        res.scratched.setdefault(race_id, set()).add(boat)
                else:
                    cur = con.execute(f"UPDATE entries SET {item}=? WHERE race_id=? AND boat_no=?",
                                      (float(value), race_id, boat))
                    if cur.rowcount == 0:
                        raise ValueError("該当するレース・艇が番組表にない")
                res.applied += 1
            except (KeyError, ValueError) as e:
                res.errors.append(f"manual_input.csv {n}行目: {e}")
    con.commit()
    return res
