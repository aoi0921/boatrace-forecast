"""番組表（Bファイル）の解析。すべてレース前に公開される情報。

注意: 「今節成績」「早見」列は取り込まない。ファイルが当日中に更新されることがあり、
同日の先行レース結果が混ざる恐れがあるため（リーク防止）。今節成績が必要なら成績ファイルから再計算する。
"""
import re

from .config import VENUES
from .textutil import field, norm, split_venue_blocks, to_float, to_int

RACE_HEAD = re.compile(r"^(\d{1,2})R (.*?) H(\d{3,4})m.*?締切予定(\d{1,2}:\d{2})")
DAY_RE = re.compile(r"第 ?(\d+)日")


def _parse_entry(line: bytes) -> dict | None:
    """艇ごとの1行（固定長, バイト位置）を辞書にする。"""
    boat = field(line, 0, 1)
    toban = field(line, 2, 6)
    if not (boat.isdigit() and toban.isdigit()):
        return None
    return {
        "boat_no": int(boat),
        "toban": int(toban),
        "racer_name": field(line, 6, 14).replace(" ", ""),
        "age": to_int(field(line, 14, 16)),
        "branch": field(line, 16, 20),
        "weight_kg": to_float(field(line, 20, 22)),
        "racer_class": field(line, 22, 24),
        "nat_win_rate": to_float(field(line, 24, 29)),
        "nat_2rate": to_float(field(line, 29, 35)),
        "loc_win_rate": to_float(field(line, 35, 40)),
        "loc_2rate": to_float(field(line, 40, 46)),
        "motor_no": to_int(field(line, 46, 49)),
        "motor_2rate": to_float(field(line, 49, 55)),
        "boat_id": to_int(field(line, 55, 58)),
        "boat_2rate": to_float(field(line, 58, 64)),
    }


def parse_program(raw: bytes, race_date: str):
    """Bファイル1日分 → (races, entries) のリスト。race_date は YYYY-MM-DD。"""
    races, entries = [], []
    ymd = race_date.replace("-", "")
    for venue_code, lines in split_venue_blocks(raw, b"BBGN", b"BEND"):
        text_lines = [norm(l.decode("cp932", errors="replace")) for l in lines]
        meet_title, meet_day = None, None
        venue_name = VENUES.get(venue_code)
        for t in text_lines[:12]:
            if t.startswith("ボートレース") and "日" in t:
                m = DAY_RE.search(t)
                meet_day = int(m.group(1)) if m else None
                break
        for t in text_lines[:12]:
            if t and not t.startswith(("ボートレース", "***", "-", "第")) and "番組表" not in t:
                meet_title = t
                break
        current = None
        for raw_line, t in zip(lines, text_lines):
            m = RACE_HEAD.match(t)
            if m:
                rno = int(m.group(1))
                current = f"{ymd}_{venue_code:02d}_{rno:02d}"
                races.append({
                    "race_id": current, "race_date": race_date, "venue_code": venue_code,
                    "venue_name": venue_name, "race_no": rno, "meet_title": meet_title,
                    "meet_day": meet_day, "race_type": m.group(2).strip(),
                    "distance_m": int(m.group(3)), "deadline_time": m.group(4),
                })
                continue
            if current:
                e = _parse_entry(raw_line)
                if e:
                    e["race_id"] = current
                    entries.append(e)
    return races, entries
