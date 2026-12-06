"""直前情報ページ（HTML）の解析。一括ダウンロードに無い項目だけを取る:
チルト・部品交換・プロペラ・当日体重/調整重量・スタート展示・気温/水温・グレード・最終日判定。

リーク注意: 過去レースのページの水面気象は「nR時点」（=直前レースの時点）で表示される。
ただし1Rなど直前レースが無い場合は「HH:MM現在」= 当日の最新値になり、レース後の観測を含みうる。
そのため bi_weather_is_prerace で区別し、予測に使うのは 1 のものだけとする。
"""
import re
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

GRADE_CLASS_RE = re.compile(r"^is-(SG|G1|G2|G3|ippan)")
WEATHER_ICON = re.compile(r"is-weather(\d+)")
WIND_ICON = re.compile(r"is-wind(\d+)")
NUM = re.compile(r"-?(?:\d+\.?\d*|\.\d+)")  # ".05" のような先頭ゼロ省略にも対応

# 公式ページ冒頭のXML宣言による警告を抑止（HTMLとして正しく解析できる）
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


def _num(text: str):
    m = NUM.search(text or "")
    return float(m.group()) if m else None


def _clean(text: str) -> str:
    return (text or "").replace("\xa0", "").strip()


def parse_beforeinfo(html: str, race_no: int) -> dict | None:
    soup = BeautifulSoup(html, "lxml")
    race, boats = {}, {}

    # グレード（見出しのクラス名）
    head = soup.select_one("div.heading2_title")
    if head is None:
        return None
    # クラス名は is-G3b / is-G1a / is-SGa / is-ippan のように末尾に装飾が付く
    race["grade"] = None
    for cls in head.get("class", []):
        m = GRADE_CLASS_RE.match(cls)
        if m:
            race["grade"] = "一般" if m.group(1) == "ippan" else m.group(1)
            break

    # 最終日判定: 日付タブの最後が選択中か
    active = soup.select_one("ul.tab2_tabs li.is-active2")
    if active is not None:
        race["is_final_day"] = int("最終日" in active.get_text())

    # 選手ごとの直前情報（艇ごとに tbody が1つ）
    for tb in soup.select("table tbody.is-fs12"):
        tds = tb.select("tr")[0].find_all("td", recursive=False)
        if len(tds) < 8 or not _clean(tds[0].get_text()).isdigit():
            continue
        boat = int(_clean(tds[0].get_text()))
        parts = [_clean(li.get_text()) for li in tds[7].select("li")]
        rows = tb.select("tr")
        adjust = rows[2].find("td") if len(rows) > 2 else None
        boats[boat] = {
            "bi_weight_kg": _num(tds[3].get_text()),
            # 展示タイム。過去分は競走成績(K)の値と同じ（確認済み）。当日の予測ではここから取る
            "exhibition_time": _num(tds[4].get_text()),
            "bi_tilt": _num(tds[5].get_text()),
            "bi_propeller": _clean(tds[6].get_text()) or None,
            "bi_parts_exchange": ",".join(p for p in parts if p) or None,
            "bi_adjust_weight": _num(adjust.get_text()) if adjust else None,
        }

    # スタート展示: 表示順 = 展示での進入コース順
    for course, div in enumerate(soup.select("div.table1_boatImage1"), start=1):
        num = div.select_one(".table1_boatImage1Number")
        tm = div.select_one(".table1_boatImage1Time")
        if not num or not _clean(num.get_text()).isdigit():
            continue
        b = boats.setdefault(int(_clean(num.get_text())), {})
        b["bi_exhibit_course"] = course
        st = _clean(tm.get_text()) if tm else ""
        v = _num(st.replace("F", ""))
        b["bi_exhibit_st"] = (-v if st.startswith("F") else v) if v is not None else None

    # 水面気象
    title = soup.select_one("p.weather1_title")
    label = _clean(title.get_text()).replace("水面気象情報", "").strip() if title else None
    race["bi_weather_label"] = label
    m = re.match(r"(\d+)R時点", label or "")
    race["bi_weather_is_prerace"] = int(bool(m) and int(m.group(1)) < race_no)

    def unit(cls):
        return soup.select_one(f"div.weather1_bodyUnit.{cls}")

    w = unit("is-weather")
    race["bi_weather"] = _clean(w.select_one(".weather1_bodyUnitLabelTitle").get_text()) if w else None
    wd = unit("is-windDirection")
    icon = wd.select_one("p") if wd else None
    m2 = WIND_ICON.search(" ".join(icon.get("class", []))) if icon else None
    race["bi_wind_dir"] = int(m2.group(1)) if m2 else None
    for key, cls in (("bi_air_temp_c", "is-direction"), ("bi_wind_speed_m", "is-wind"),
                     ("bi_water_temp_c", "is-waterTemperature"), ("bi_wave_cm", "is-wave")):
        u = unit(cls)
        d = u.select_one(".weather1_bodyUnitLabelData") if u else None
        race[key] = _num(d.get_text()) if d else None
    return {"race": race, "boats": boats}
