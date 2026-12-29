"""予測用の特徴量（1行＝1艇×1レース）を作る。

データリーク対策（CLAUDE.md「絶対に守るルール」）:
- 結果列（res_ で始まる列）は正解ラベル作成にだけ使い、特徴量には入れない。
- 気象は直前情報（bi_）のうち、レース前の値と確認できたもの（bi_weather_is_prerace=1）だけ使う。
- 進入コースは本番ではなく展示の進入（bi_exhibit_course）を使う。
- 選手期別成績は、適用開始日（available_from）がレース日以前の最新期だけを結合する。
"""
import sqlite3

import numpy as np
import pandas as pd

from . import form
from . import technique as technique_mod
from .technique import TECH_FEATURES  # noqa: F401  決まり手の列（FEATURES とは別の一覧。候補のモデルだけが使う）

CLASS_RANK = {"A1": 4, "A2": 3, "B1": 2, "B2": 1}
CATEGORICAL = ["venue_code", "grade", "race_type", "bi_weather", "bi_wind_dir"]

# 学習に使う列（これ以外の列は特徴量に入れない）
FEATURES = [
    # レース条件
    "venue_code", "race_no", "distance_m", "meet_day", "is_final_day", "grade", "race_type",
    # 気象（レース前の値のみ）
    "bi_weather", "bi_wind_dir", "bi_wind_speed_m", "bi_wave_cm", "bi_air_temp_c", "bi_water_temp_c",
    # 艇・選手（番組表）
    "boat_no", "course", "class_rank", "age", "weight_kg", "nat_win_rate", "nat_2rate", "loc_win_rate",
    "loc_2rate", "motor_2rate", "boat_2rate",
    # 直前情報
    "exhibition_time", "bi_tilt", "bi_exhibit_st", "bi_adjust_weight", "has_propeller", "has_parts",
    # 選手期別成績（適用済みの期）
    "p_win_rate", "p_top2_rate", "p_avg_st", "p_starts", "pc_starts", "pc_top2_rate", "pc_avg_st", "pc_firsts_rate",
    # レース内での相対値（同じレースの6艇の中での位置）
    "ex_time_rank", "ex_time_diff", "nat_rate_rank", "nat_rate_gap", "motor_rank", "st_rank",
    "p_win_rank", "pc_top2_rank",
] + form.FORM_FEATURES  # 直近の調子（前日までの結果から。2026-12-08 実験で改善を確認し採用）


def _load_raw(con: sqlite3.Connection, start: str, end: str, require_result: bool = True) -> pd.DataFrame:
    # 学習・検証は結果の出た成立レースだけ。予測（サイト用）は結果前のレースも含め、中止だけ除く
    status_filter = "r.res_status = '成立'" if require_result else "IFNULL(r.res_status, '') != '中止'"
    sql = f"""
    SELECT e.race_id, r.race_date, r.venue_code, r.race_no, r.distance_m, r.meet_day, r.is_final_day,
           r.grade, r.race_type, r.bi_weather, r.bi_wind_dir, r.bi_wind_speed_m, r.bi_wave_cm,
           r.bi_air_temp_c, r.bi_water_temp_c, r.bi_weather_is_prerace,
           e.boat_no, e.toban, e.racer_class, e.age, e.weight_kg, e.nat_win_rate, e.nat_2rate,
           e.loc_win_rate, e.loc_2rate, e.motor_2rate, e.boat_2rate, e.exhibition_time, e.bi_tilt,
           e.bi_exhibit_st, e.bi_adjust_weight, e.bi_exhibit_course, e.bi_propeller, e.bi_parts_exchange,
           e.res_rank
    FROM entries e JOIN races r USING(race_id)
    WHERE r.race_date BETWEEN ? AND ? AND {status_filter}
    """
    return pd.read_sql_query(sql, con, params=(start, end))


def _attach_period(con: sqlite3.Connection, df: pd.DataFrame) -> pd.DataFrame:
    """レース日以前に適用開始された最新の期別成績を、選手ごとに結合する（merge_asof）。"""
    per = pd.read_sql_query("SELECT * FROM racer_periods", con)
    per["available_from"] = pd.to_datetime(per["available_from"])
    df["race_dt"] = pd.to_datetime(df["race_date"])
    df = df.sort_values("race_dt")
    per = per.sort_values("available_from").drop(columns=["racer_class"])
    out = pd.merge_asof(df, per, left_on="race_dt", right_on="available_from", by="toban", direction="backward")
    return out


def _course_stats(df: pd.DataFrame) -> pd.DataFrame:
    """展示の進入コース（なければ艇番）に対応するコース別成績を取り出す。"""
    df["course"] = df["bi_exhibit_course"].fillna(df["boat_no"]).astype(int).clip(1, 6)
    for name in ("starts", "top2_rate", "avg_st", "firsts"):
        cols = np.stack([df[f"c{c}_{name}"].to_numpy(dtype=float) for c in range(1, 7)], axis=1)
        df[f"pc_{name}"] = cols[np.arange(len(df)), df["course"].to_numpy() - 1]
    df["pc_firsts_rate"] = df["pc_firsts"] / df["pc_starts"].replace(0, np.nan)
    return df


def _relative(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("race_id")
    df["ex_time_rank"] = g["exhibition_time"].rank(method="min")
    df["ex_time_diff"] = df["exhibition_time"] - g["exhibition_time"].transform("mean")
    df["nat_rate_rank"] = g["nat_win_rate"].rank(method="min", ascending=False)
    df["nat_rate_gap"] = df["nat_win_rate"] - g["nat_win_rate"].transform("max")
    df["motor_rank"] = g["motor_2rate"].rank(method="min", ascending=False)
    df["st_rank"] = g["bi_exhibit_st"].rank(method="min")
    df["p_win_rank"] = g["p_win_rate"].rank(method="min", ascending=False)
    df["pc_top2_rank"] = g["pc_top2_rate"].rank(method="min", ascending=False)
    return df


def build(con: sqlite3.Connection, start: str, end: str, require_result: bool = True,
          technique: bool = False) -> pd.DataFrame:
    """technique=True のときだけ、決まり手の傾向の列（TECH_FEATURES。src/boatrace/technique.py）も足す。
    既定（False）は今までと全く同じ。"""
    df = _load_raw(con, start, end, require_result)
    # 当日の展示前などで列が全部空だと、文字列型として読まれてしまうため数値にそろえる
    text_cols = {"race_id", "race_date", "grade", "race_type", "bi_weather", "racer_class",
                 "bi_propeller", "bi_parts_exchange"}
    for c in df.columns.difference(list(text_cols)):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = _attach_period(con, df)
    df = _course_stats(df)
    df = df.rename(columns={"win_rate": "p_win_rate", "top2_rate": "p_top2_rate", "avg_st": "p_avg_st",
                            "starts": "p_starts"})
    # レース後の値かもしれない気象は使わない（1Rなど）
    pre = df["bi_weather_is_prerace"] == 1
    for c in ("bi_weather", "bi_wind_dir", "bi_wind_speed_m", "bi_wave_cm", "bi_air_temp_c", "bi_water_temp_c"):
        df.loc[~pre, c] = np.nan if df[c].dtype != object else None
    df["class_rank"] = df["racer_class"].map(CLASS_RANK)
    df["has_propeller"] = df["bi_propeller"].notna().astype(int)
    df["has_parts"] = df["bi_parts_exchange"].notna().astype(int)
    df = _relative(df)
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    # 正解ラベル（特徴量には入れない）
    df["y_win"] = (df["res_rank"] == 1).astype(int)
    df["y_top2"] = df["res_rank"].isin([1, 2]).astype(int)
    if not df.empty:
        df = form.add_form(con, df)  # 直近の調子（レース日の前日までの結果だけ。当日の他のレースは使わない）
        if technique:  # 決まり手の傾向（窓 [D−365, D−1] の結果だけ。そのレース・当日の他のレースは使わない）
            df = technique_mod.add_to_build(con, df)
    return df.sort_values(["race_date", "race_id", "boat_no"]).reset_index(drop=True)
