"""競走成績（Kファイル）の解析。着順・払戻金（正解ラベル）と、展示タイム（レース前情報）を取り出す。"""
import re

from .textutil import field, norm, split_venue_blocks, to_float, to_int

RACE_HEAD = re.compile(
    r"^(\d{1,2})R (.*?) H(\d{3,4})m (\S+) 風 (\S+) (\d+)m 波 (\d+)cm"
)
PAYOUT_RE = re.compile(r"^(単勝|複勝|2連単|2連複|拡連複|3連単|3連複)?\s*(.*)$")
COMBO_AMOUNT = re.compile(r"(\d(?:-\d){0,2})\s+(\d+)(?:\s+人気\s+(\d+))?")
CANCELLED = re.compile(r"^(\d{1,2})R 中 ?止")  # 冒頭の払戻金一覧に出る「nR 中止」


def _st_value(s: str):
    """スタートタイミング文字列 → 数値。フライング(F)は負値、出遅れ(L)等は None。"""
    s = s.strip()
    if s.startswith("F"):
        v = to_float(s[1:])
        return -v if v is not None else None
    return to_float(s)


def _parse_row(line: bytes) -> dict | None:
    """着順行（66バイト固定長）。"""
    if len(line) < 56:
        return None
    toban = field(line, 8, 12)
    boat = field(line, 5, 7)
    if not (toban.isdigit() and boat.isdigit()):
        return None
    rank_text = field(line, 2, 4)
    return {
        "boat_no": int(boat),
        "toban": int(toban),
        "res_rank_text": rank_text,
        "res_rank": int(rank_text) if rank_text.isdigit() and 1 <= int(rank_text) <= 6 else None,
        "exhibition_time": to_float(field(line, 37, 43)),
        "res_course": to_int(field(line, 43, 47)),
        "res_st": _st_value(field(line, 47, 55)),
        "res_race_time": (lambda s: s if any(c.isdigit() for c in s) else None)(field(line, 55, 66)),
    }


def parse_result(raw: bytes, race_date: str):
    """Kファイル1日分 → (races, entries, payouts)。"""
    races, entries, payouts = [], [], []
    ymd = race_date.replace("-", "")
    for venue_code, lines in split_venue_blocks(raw, b"KBGN", b"KEND"):
        current, bet_type = None, None
        for raw_line in lines:
            t = norm(raw_line.decode("cp932", errors="replace"))
            m = RACE_HEAD.match(t)
            if m:
                rno = int(m.group(1))
                current = {
                    "race_id": f"{ymd}_{venue_code:02d}_{rno:02d}", "race_date": race_date,
                    "venue_code": venue_code, "race_no": rno,
                    "res_weather": m.group(4), "res_wind_dir": m.group(5),
                    "res_wind_speed_m": float(m.group(6)), "res_wave_cm": float(m.group(7)),
                    "res_status": "成立", "res_technique": None,
                    "res_nirenpuku": None, "res_nirenpuku_payout": None, "res_nirenpuku_popularity": None,
                }
                # 見出しの次行末尾に決まり手が来るので、見出し行の後でまとめて拾う
                races.append(current)
                bet_type = None
                continue
            if current is None:
                cm = CANCELLED.match(t)
                if cm:
                    rno = int(cm.group(1))
                    races.append({"race_id": f"{ymd}_{venue_code:02d}_{rno:02d}", "race_date": race_date,
                                  "venue_code": venue_code, "race_no": rno, "res_status": "中止"})
                continue
            if t.startswith("着 艇 登番"):
                last = t.split(" ")[-1]
                current["res_technique"] = None if last.endswith("タイム") else last
                continue
            row = _parse_row(raw_line)
            if row:
                row["race_id"] = current["race_id"]
                entries.append(row)
                continue
            pm = PAYOUT_RE.match(t)
            if pm and pm.group(1):
                bet_type = pm.group(1)
            body = pm.group(2) if pm else ""
            if bet_type == "2連複" and "不成立" in body:
                current["res_status"] = "2連複不成立"
            if bet_type and body:
                for cm in COMBO_AMOUNT.finditer(body):
                    rec = {"race_id": current["race_id"], "bet_type": bet_type, "combo": cm.group(1),
                           "amount": int(cm.group(2)),
                           "popularity": int(cm.group(3)) if cm.group(3) else None}
                    payouts.append(rec)
                    if bet_type == "2連複" and current["res_nirenpuku"] is None:
                        current["res_nirenpuku"] = rec["combo"]
                        current["res_nirenpuku_payout"] = rec["amount"]
                        current["res_nirenpuku_popularity"] = rec["popularity"]
            if not t:
                bet_type = None
    return races, entries, payouts

