"""公式のレース結果ページ（raceresult）の解析。当日中に結果を見せるためだけに使う。

ここで得た値は live_results テーブルに入れ、予測の特徴量には使わない（同じ日の後のレースへの混入を防ぐ）。
翌日以降の答え合わせの正本は、一括ダウンロードの競走成績（K ファイル）。
"""
import re
import unicodedata
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

_ST = re.compile(r"^([1-6])\s*(F)?\s*\.?(\d{2})?")


def _text(el) -> str:
    return unicodedata.normalize("NFKC", el.get_text(" ", strip=True)) if el else ""


def _num(text: str):
    m = re.search(r"-?\d+(\.\d+)?", text)
    return float(m.group()) if m else None


def _table(soup, title: str):
    """見出し（thead の最初の th）が title で始まる表。"""
    for t in soup.select("table"):
        th = t.select_one("thead th")
        if th and _text(th).startswith(title):
            return t
    return None


def parse_raceresult(html: str) -> dict | None:
    """結果があれば dict、まだ結果が出ていなければ None を返す。

    戻り値: status（ok / void）, finish（1着からの艇番リスト）, technique, courses（コース→艇番）,
            st（艇番→ST。フライングは負値、出遅れは None）, wind_speed_m, wave_cm, weather
    """
    soup = BeautifulSoup(html, "lxml")
    order = _table(soup, "着")
    finish = []
    if order:
        for tr in order.select("tbody tr"):
            tds = tr.select("td")
            if len(tds) < 2:
                continue
            rank, boat = _text(tds[0]), _text(tds[1])
            if rank.isdigit() and boat.isdigit():
                finish.append((int(rank), int(boat)))
    finish = [b for _, b in sorted(finish)]

    note = _text(_table(soup, "備考")) + _text(_table(soup, "返還"))
    if not finish:
        # 中止・不成立なら結果としてしまう（何度も取りに行かない）。それ以外はまだ結果が出ていない
        return {"status": "void", "finish": [], "technique": None, "courses": {}, "st": {},
                "wind_speed_m": None, "wave_cm": None, "weather": None} if "中止" in note else None

    courses, st = {}, {}
    start = _table(soup, "スタート情報")
    if start:
        for course, tr in enumerate(start.select("tbody tr"), 1):
            m = _ST.match(_text(tr))
            if not m:
                continue
            boat = int(m.group(1))
            courses[course] = boat
            if m.group(3):
                v = int(m.group(3)) / 100
                st[boat] = -v if m.group(2) else v

    tech = _text(_table(soup, "決まり手").select_one("tbody td")) if _table(soup, "決まり手") else ""
    weather = {}
    for unit in soup.select(".weather1_bodyUnit"):
        cls = " ".join(unit.get("class", []))
        data = _text(unit.select_one(".weather1_bodyUnitLabelData"))
        if "is-wind" in cls and "Direction" not in cls:
            weather["wind_speed_m"] = _num(data)
        elif "is-wave" in cls:
            weather["wave_cm"] = _num(data)
        elif "is-weather" in cls:
            weather["weather"] = _text(unit) or None
    return {"status": "ok", "finish": finish, "technique": tech or None, "courses": courses, "st": st,
            "wind_speed_m": weather.get("wind_speed_m"), "wave_cm": weather.get("wave_cm"),
            "weather": weather.get("weather")}
