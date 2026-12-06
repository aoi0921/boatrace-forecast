"""選手期別成績（fanYYMM.lzh, 公式「ファン手帳」データ）の解析。

レイアウトは公式 https://www.boatrace.jp/owpc/pc/extra/data/layout.html （1行416バイト固定長）。
リーク防止: 成績の算出期間が終わった後、その成績で級別が適用される期の開始日を
available_from とし、それ以降のレースでのみ使う。
  fanYY04（11/1〜4/30 の成績）→ 同年 7/1 から
  fanYY10（5/1〜10/31 の成績）→ 翌年 1/1 から
"""
from .textutil import field, to_int

# (項目キー, バイト数)。公式レイアウトの順番どおり
_HEAD = [
    ("toban", 4), ("name", 16), ("kana", 15), ("branch", 4), ("racer_class", 2),
    ("era", 1), ("birth", 6), ("sex", 1), ("age", 2), ("height", 3), ("weight", 2),
    ("blood", 2), ("win_rate", 4), ("top2_rate", 4), ("firsts", 3), ("seconds", 3),
    ("starts", 3), ("finals", 2), ("wins", 2), ("avg_st", 3),
]
_COURSE_SUMMARY = [(f"c{c}_{k}", n) for c in range(1, 7)
                   for k, n in (("starts", 3), ("top2_rate", 4), ("avg_st", 3), ("avg_st_rank", 3))]
_MID = [
    ("prev_class", 2), ("prev2_class", 2), ("prev3_class", 2), ("prev_index", 4), ("cur_index", 4),
    ("year", 4), ("half", 1), ("calc_from", 8), ("calc_to", 8), ("training_term", 3),
]
_COURSE_DETAIL = [(f"c{c}_{k}", n) for c in range(1, 7)
                  for k, n in (("firsts", 3), ("seconds", 3), ("thirds", 3), ("fourths", 3),
                               ("fifths", 3), ("sixths", 3), ("f", 2), ("l0", 2), ("l1", 2),
                               ("k0", 2), ("k1", 2), ("s0", 2), ("s1", 2), ("s2", 2))]
_TAIL = [("nc_l0", 2), ("nc_l1", 2), ("nc_k0", 2), ("nc_k1", 2), ("hometown", 6)]
LAYOUT = _HEAD + _COURSE_SUMMARY + _MID + _COURSE_DETAIL + _TAIL
RECORD_BYTES = sum(n for _, n in LAYOUT)  # = 416

# 「0756 → 7.56」のように小数点位置が決まっている項目
_SCALE = {"win_rate": 100, "top2_rate": 10, "avg_st": 100}
for _c in range(1, 7):
    _SCALE.update({f"c{_c}_top2_rate": 10, f"c{_c}_avg_st": 100, f"c{_c}_avg_st_rank": 100})


def available_from(period_code: str) -> str:
    yy, mm = int(period_code[:2]), period_code[2:]
    return f"20{yy:02d}-07-01" if mm == "04" else f"20{yy + 1:02d}-01-01"


def _split(line: bytes) -> dict:
    out, pos = {}, 0
    for key, n in LAYOUT:
        out[key] = field(line, pos, pos + n)
        pos += n
    return out


def _date(s: str):
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}" if len(s) == 8 and s.isdigit() else None


def parse_racer_period(raw: bytes, period_code: str) -> list[dict]:
    rows = []
    for line in raw.split(b"\r\n"):
        if len(line) < RECORD_BYTES:
            continue
        f = _split(line)
        if not f["toban"].isdigit():
            continue
        rec = {"toban": int(f["toban"]), "period_code": period_code,
               "calc_from": _date(f["calc_from"]), "calc_to": _date(f["calc_to"]),
               "available_from": available_from(period_code), "racer_class": f["racer_class"]}
        for key in ["win_rate", "top2_rate", "starts", "firsts", "seconds", "avg_st"] + [
            f"c{c}_{k}" for c in range(1, 7)
            for k in ("starts", "top2_rate", "avg_st", "avg_st_rank", "firsts", "seconds")
        ]:
            v = to_int(f[key])
            rec[key] = (v / _SCALE[key]) if (v is not None and key in _SCALE) else v
        rows.append(rec)
    return rows
