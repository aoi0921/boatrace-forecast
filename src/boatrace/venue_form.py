"""実験用：場に関わる直近の成績の特徴量（2026-12-15 大村の実験。本番の features.FEATURES には入れない）。

すべて「レース日の前日まで」の成立レースの結果だけから作る（form.py と同じ仕組み：累積和を
merge_asof(allow_exact_matches=False) で引くので、当日の他レースも未来も入らない）。
  vc180_win_rate / vc180_top2_rate : その場・予定コース（展示進入、なければ艇番）の直近180日の1着率・2着以内率（全選手）
  vc30_win_rate                    : 同じく直近30日の1着率
  pv180_starts / pv180_win_rate / pv180_top2_rate : 選手のその場での直近180日の出走数・1着率・2着以内率
  m90_starts / m90_top2_rate       : その場・同じ番号のモーターの直近90日の出走数・2着以内率
  pv180_top2_rank / m90_top2_rank  : 上の2つのレース内（6艇）の順位
過去の本番コース（res_course）・着順（res_rank）は「過去のレースの集計」にだけ使う。
窓の始まりがデータの最古日より前になる行は空（NaN）にする（form.py と同じ）。
"""
import numpy as np
import pandas as pd

from . import form

VENUE_FEATURES = [
    "vc180_win_rate", "vc180_top2_rate", "vc30_win_rate",
    "pv180_starts", "pv180_win_rate", "pv180_top2_rate",
    "m90_starts", "m90_top2_rate",
    "pv180_top2_rank", "m90_top2_rank",
]


def add_venue_form(df: pd.DataFrame, h: pd.DataFrame) -> pd.DataFrame:
    """df（features.build の結果。motor_no・toban・course・venue_code・race_date を持つ）に VENUE_FEATURES を足す。
    h＝form.load_history の結果（レース日の前日までだけが使われる）。行の順序は保つ。"""
    data_start = h["date"].min()
    q = df[["race_date", "venue_code", "toban", "motor_no", "course"]].copy().reset_index(drop=True)
    q["venue_code"] = q["venue_code"].astype(int)
    q["race_dt"] = pd.to_datetime(q["race_date"])
    for n in (30, 90, 180):
        q[f"s{n}"] = q["race_dt"] - pd.Timedelta(days=n)
    out = pd.DataFrame(index=np.arange(len(q)))

    hc = h.dropna(subset=["res_course"]).copy()
    hc["course"] = hc["res_course"].astype(int)
    cum_vc = form._daily_cum(hc, ["venue_code", "course"])
    for n in (180, 30):
        w = form._window(cum_vc, q, ["venue_code", "course"], f"s{n}")
        ok = (q[f"s{n}"] >= data_start).to_numpy()
        out[f"vc{n}_win_rate"] = np.where(ok, form._rate(w["win"], w["started"]), np.nan)
        if n == 180:
            out["vc180_top2_rate"] = np.where(ok, form._rate(w["top2"], w["started"]), np.nan)

    w = form._window(form._daily_cum(h, ["toban", "venue_code"]), q, ["toban", "venue_code"], "s180")
    ok = (q["s180"] >= data_start).to_numpy()
    out["pv180_starts"] = np.where(ok, w["started"], np.nan)
    out["pv180_win_rate"] = np.where(ok, form._rate(w["win"], w["started"]), np.nan)
    out["pv180_top2_rate"] = np.where(ok, form._rate(w["top2"], w["started"]), np.nan)

    hm = h.dropna(subset=["motor_no"])
    w = form._window(form._daily_cum(hm, ["venue_code", "motor_no"]), q, ["venue_code", "motor_no"], "s90")
    ok = (q["s90"] >= data_start).to_numpy()
    out["m90_starts"] = np.where(ok, w["started"], np.nan)
    out["m90_top2_rate"] = np.where(ok, form._rate(w["top2"], w["started"]), np.nan)

    res = df.reset_index(drop=True).copy()
    for c in out.columns:
        res[c] = out[c].to_numpy()
    g = res.groupby("race_id")
    res["pv180_top2_rank"] = g["pv180_top2_rate"].rank(method="min", ascending=False)
    res["m90_top2_rank"] = g["m90_top2_rate"].rank(method="min", ascending=False)
    res.index = df.index
    return res
