"""実験用：選手の進入コース別の着順の回数（2026-12-15 ユーザー指示。本番の features.FEATURES には入れない）。

選手×予定コース（展示進入、なければ艇番）について、直近365日（レース日の前日まで）の過去レースでの
1〜6着それぞれの回数と割合を数える。過去レースのコースは本番の進入（res_course）で、これは
「過去のレースの集計」にだけ使う。数え方は form.py と同じ（欠場は数えない。フライング・出遅れ・失格は
出走に数え、着順には入れない）。累積和を merge_asof(allow_exact_matches=False) で引くので、
当日の他のレースも未来も入らない。データの最古日より前は数えられないため、学習期間の初めは窓が短い。
  rc_n            出走数
  rc_c1〜rc_c6    1〜6着の回数
  rc_p1〜rc_p6    1〜6着の割合（出走数あたり）
  rc_out_rate     着順が付かなかった割合（フライング・出遅れ・失格）
  rc_avg_rank     平均着順（着順が付いた走だけ）
  rc_p1_rank      rc_p1 のレース内（6艇）の順位
"""
import numpy as np
import pandas as pd

WIN_DAYS = 365
RANKS = range(1, 7)
COURSE_RANK_FEATURES = (["rc_n"] + [f"rc_c{k}" for k in RANKS] + [f"rc_p{k}" for k in RANKS]
                        + ["rc_out_rate", "rc_avg_rank", "rc_p1_rank"])
_VALS = ["started", "fin", "rank_sum"] + [f"r{k}" for k in RANKS]


def _cum(h: pd.DataFrame) -> pd.DataFrame:
    d = h.groupby(["toban", "course", "date"], sort=False)[_VALS].sum().reset_index()
    d = d.sort_values(["toban", "course", "date"])
    d[_VALS] = d.groupby(["toban", "course"], sort=False)[_VALS].cumsum()
    return d


def _before(cum: pd.DataFrame, q: pd.DataFrame, at: str) -> pd.DataFrame:
    """q の各行の日付 q[at] より『前』（同じ日は含まない）の最新の累積。無ければ 0。"""
    left = q[["toban", "course", at]].copy()
    left["_i"] = np.arange(len(q))
    left = left.dropna().sort_values(at)
    right = cum.rename(columns={"date": at}).sort_values(at)
    for k in ("toban", "course"):
        left[k] = left[k].astype("int64")
        right[k] = right[k].astype("int64")
    m = pd.merge_asof(left, right, on=at, by=["toban", "course"], direction="backward", allow_exact_matches=False)
    out = pd.DataFrame(0.0, index=np.arange(len(q)), columns=_VALS)
    out.loc[m["_i"].to_numpy(), _VALS] = m[_VALS].fillna(0).to_numpy()
    return out


def add_course_ranks(df: pd.DataFrame, h: pd.DataFrame) -> pd.DataFrame:
    """df（toban・course・race_date・race_id を持つ）に COURSE_RANK_FEATURES を足す。h＝form.load_history の結果。"""
    hc = h.dropna(subset=["res_course"]).copy()
    hc["course"] = hc["res_course"].astype(int)
    for k in RANKS:
        hc[f"r{k}"] = (hc["res_rank"] == k).astype(int)
    cum = _cum(hc)
    q = df[["toban", "course", "race_date"]].copy().reset_index(drop=True)
    q["race_dt"] = pd.to_datetime(q["race_date"])
    q["s"] = q["race_dt"] - pd.Timedelta(days=WIN_DAYS)
    w = _before(cum, q, "race_dt") - _before(cum, q, "s")
    n = w["started"].to_numpy()
    den = np.where(n > 0, n, np.nan)
    out = {"rc_n": n}
    for k in RANKS:
        out[f"rc_c{k}"] = w[f"r{k}"].to_numpy()
    for k in RANKS:
        out[f"rc_p{k}"] = out[f"rc_c{k}"] / den
    out["rc_out_rate"] = (n - w["fin"].to_numpy()) / den
    fin = w["fin"].to_numpy()
    out["rc_avg_rank"] = w["rank_sum"].to_numpy() / np.where(fin > 0, fin, np.nan)
    res = df.reset_index(drop=True).copy()
    for c, v in out.items():
        res[c] = v
    res["rc_p1_rank"] = res.groupby("race_id")["rc_p1"].rank(method="min", ascending=False)
    res.index = df.index
    return res
