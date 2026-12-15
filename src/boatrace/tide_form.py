"""実験用：大村の潮の特徴量と「潮の状態×コース」の過去の成績（2026-12-15。本番の features.FEATURES には入れない）。

  TIDE_FEATURES（tide.py）       : 締切予定時刻の潮位・1時間の変化・満潮/干潮からの時間・その日の干満差・潮の状態。
                                   日時と潮位ファイルだけで決まる（結果は使わない）。大村以外は空（NaN）。
  TIDE_COURSE_FEATURES           : 大村の過去のレース（レース日の前日まで・直近365日）で、今回と同じ潮の状態×
                                   予定コース（展示進入、なければ艇番）の1着率・2着以内率・出走数と、
                                   同じコースの全体（潮の状態を問わない）との差。大村以外は空。
過去レースの潮の状態は、その過去レースの締切予定時刻から求める。過去レースの本番の進入（res_course）と
着順は「過去のレースの集計」にだけ使う。累積和を merge_asof(allow_exact_matches=False) で引くので、
当日の他のレースも未来も入らない（form.py と同じ仕組み）。データの最古日（2023-11-07）より前は数えられない
ため、学習期間の初めは窓が365日より短い（その分は出走数が少なく出る）。
"""
import sqlite3

import numpy as np
import pandas as pd

from . import form, tide

OMURA = 24
WIN_DAYS = 365
TIDE_FEATURES = list(tide.TIDE_FEATURES)
TIDE_COURSE_FEATURES = ["tc_starts", "tc_win_rate", "tc_top2_rate", "tc_win_diff", "tc_top2_diff"]


def deadlines(con: sqlite3.Connection, start: str, end: str) -> pd.DataFrame:
    """場・日・レース番号ごとの締切予定時刻（番組表の値。レース前に分かる）。"""
    return pd.read_sql_query("SELECT race_id, race_date, venue_code, race_no, deadline_time FROM races "
                             "WHERE race_date BETWEEN ? AND ?", con, params=(start, end))


def tide_for(races: pd.DataFrame, hs, ev, lag_h: float) -> pd.DataFrame:
    """races（race_date・deadline_time を持つ）の各行の潮の特徴量。行の順序は保つ。"""
    return tide.at_times(tide.deadline_times(races["race_date"], races["deadline_time"]), hs, ev, lag_h)


def add_tide(df: pd.DataFrame, dl: pd.DataFrame, hs, ev, lag_h: float) -> pd.DataFrame:
    """df（race_id・venue_code を持つ）に TIDE_FEATURES を足す。大村以外は NaN。"""
    r = dl[dl["venue_code"].astype(int) == OMURA][["race_id", "race_date", "deadline_time"]].reset_index(drop=True)
    r = pd.concat([r[["race_id"]], tide_for(r, hs, ev, lag_h)], axis=1)
    res = df.drop(columns=[c for c in TIDE_FEATURES if c in df.columns]).merge(r, on="race_id", how="left")
    res.index = df.index
    return res


def add_tide_course(df: pd.DataFrame, h: pd.DataFrame, dl: pd.DataFrame, hs, ev, lag_h: float) -> pd.DataFrame:
    """df（add_tide 済み。course・race_date・venue_code を持つ）に TIDE_COURSE_FEATURES を足す。
    h＝form.load_history の結果（race_date・race_no・venue_code・res_course・着順の印）。"""
    ho = h[(h["venue_code"].astype(int) == OMURA)].dropna(subset=["res_course"]).copy()
    dlo = dl[dl["venue_code"].astype(int) == OMURA][["race_date", "race_no", "deadline_time"]].drop_duplicates(
        ["race_date", "race_no"])
    ho = ho.merge(dlo, on=["race_date", "race_no"], how="left")
    ho["tstate"] = tide_for(ho, hs, ev, lag_h)["tide_state"].to_numpy()
    ho = ho.dropna(subset=["tstate"])
    ho["tstate"] = ho["tstate"].astype(int)
    ho["course"] = ho["res_course"].astype(int)
    q = df[["race_date", "course", "tide_state", "venue_code"]].copy().reset_index(drop=True)
    is_om = (q["venue_code"].astype(int) == OMURA).to_numpy() & q["tide_state"].notna().to_numpy()
    q["race_dt"] = pd.to_datetime(q["race_date"])
    q["s"] = q["race_dt"] - pd.Timedelta(days=WIN_DAYS)
    q.loc[~is_om, ["race_dt", "s"]] = pd.NaT  # 大村以外は引かない（空のまま）
    q["tstate"] = q["tide_state"].fillna(-1).astype(int)
    w = form._window(form._daily_cum(ho, ["tstate", "course"]), q, ["tstate", "course"], "s")
    wa = form._window(form._daily_cum(ho, ["course"]), q, ["course"], "s")
    out = pd.DataFrame(index=np.arange(len(q)))
    out["tc_starts"] = np.where(is_om, w["started"], np.nan)
    out["tc_win_rate"] = np.where(is_om, form._rate(w["win"], w["started"]), np.nan)
    out["tc_top2_rate"] = np.where(is_om, form._rate(w["top2"], w["started"]), np.nan)
    out["tc_win_diff"] = out["tc_win_rate"] - np.where(is_om, form._rate(wa["win"], wa["started"]), np.nan)
    out["tc_top2_diff"] = out["tc_top2_rate"] - np.where(is_om, form._rate(wa["top2"], wa["started"]), np.nan)
    res = df.reset_index(drop=True).copy()
    for c in out.columns:
        res[c] = out[c].to_numpy()
    res.index = df.index
    return res
