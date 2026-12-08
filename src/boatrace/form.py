"""「直近の調子」の特徴量。features.build の最後で足し、features.FEATURES に含める（2026-12-08 採用）。

すべて「レース日の前日まで」の過去レース（res_status='成立'）の結果だけから作る。当日の他レースは使わない。
  作り方：キー（選手・選手×場・選手×コース・場×モーター）ごとに日ごとの集計 → 累積和を作り、
  merge_asof(allow_exact_matches=False) で「レース日より前の最新の累積」を引く。
  窓 [D-N, D-1] の集計 = 累積(Dより前) − 累積(D-Nより前)。

着順が付かない走（res_rank が null）の扱い：
  - K0/K1（欠場）・S0/S1/S2 のうち「走っていない」ものを区別できないため、次のように決める。
    * K0/K1（欠場）       … 出走に数えない（走っていない）
    * F（フライング）/ L0/L1（出遅れ）/ S0/S1/S2（失格） … 出走に数える。1着・2着以内には入らない。
    * 平均着順は着順が付いた走（1〜6着）だけで計算する。
    * 着順の原文が空や '00' など不明なものは出走に数えない。
  - 平均STは res_st > 0 の走だけ（フライングの負値・欠損は除く）。
窓の始まりがデータの最初の日（データバンクの最古日）より前になる行は、その窓の特徴量を空（NaN）にする
（データが無い期間を「0走」と誤解させないため）。直近10走は、データ内にある分だけで計算する。
"""
import sqlite3

import numpy as np
import pandas as pd

WIN_30, WIN_180 = 30, 180

FORM_FEATURES = [
    # 選手の直近30日
    "f30_starts", "f30_win_rate", "f30_top2_rate", "f30_avg_rank", "f30_avg_st",
    # 選手の直近10走
    "f10_top2_rate", "f10_avg_rank",
    # 今節（同じ場・同じ開催の前日まで）
    "meet_starts", "meet_avg_rank", "meet_top2_rate",
    # 予定コースでの直近180日
    "fc180_starts", "fc180_top2_rate",
    # フライングの直近180日
    "f180_flying",
    # モーターの直近30日（同じ場・同じモーター番号）
    "m30_starts", "m30_top2_rate",
    # レース内での順位（6艇の中で）
    "f30_top2_rank", "f10_top2_rank", "f30_avg_st_rank", "meet_avg_rank_rank", "fc180_top2_rank", "m30_top2_rank",
]


def load_history(con: sqlite3.Connection, end: str) -> pd.DataFrame:
    """end 日までの成立レースの全走（1行＝1艇×1レース）と、走ごとの数え方の印。"""
    h = pd.read_sql_query(
        "SELECT r.race_date, r.race_no, r.venue_code, e.toban, e.motor_no, e.res_rank, e.res_rank_text, "
        "e.res_course, e.res_st FROM entries e JOIN races r USING(race_id) "
        "WHERE r.res_status = '成立' AND r.race_date <= ?", con, params=(end,))
    txt = h["res_rank_text"].fillna("").str.strip()
    h["date"] = pd.to_datetime(h["race_date"])
    h["fin"] = h["res_rank"].notna().astype(int)
    h["started"] = (h["fin"].astype(bool) | txt.str[0].isin(["F", "L", "S"])).astype(int)
    h["win"] = (h["res_rank"] == 1).astype(int)
    h["top2"] = h["res_rank"].isin([1, 2]).astype(int)
    h["rank_sum"] = h["res_rank"].fillna(0)
    stok = h["started"].astype(bool) & (h["res_st"] > 0)
    h["st_n"] = stok.astype(int)
    h["st_sum"] = h["res_st"].where(stok, 0.0)
    h["flying"] = txt.str.startswith("F").astype(int)
    return h


VALS = ["started", "fin", "win", "top2", "rank_sum", "st_n", "st_sum", "flying"]


def _daily_cum(h: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """キー×日 の集計の累積和（その日を含む）。"""
    d = h.groupby(keys + ["date"], sort=False)[VALS].sum().reset_index()
    d = d.sort_values(keys + ["date"])
    d[VALS] = d.groupby(keys, sort=False)[VALS].cumsum()
    return d


def _cum_before(cum: pd.DataFrame, q: pd.DataFrame, keys: list[str], at: str) -> pd.DataFrame:
    """q の各行について、日付 q[at] より『前』（同じ日は含まない）の最新の累積。無ければ 0。"""
    left = q[keys + [at]].copy()
    left["_i"] = np.arange(len(q))
    left = left.dropna(subset=keys + [at]).sort_values(at)
    right = cum.rename(columns={"date": at}).sort_values(at)
    for k in keys:  # merge_asof の by は型をそろえる必要がある
        left[k] = left[k].astype("int64")
        right[k] = right[k].astype("int64")
    m = pd.merge_asof(left, right, on=at, by=keys, direction="backward", allow_exact_matches=False)
    out = pd.DataFrame(0.0, index=np.arange(len(q)), columns=VALS)
    out.loc[m["_i"].to_numpy(), VALS] = m[VALS].fillna(0).to_numpy()
    return out


def _window(cum, q, keys, start_col: str, end_col: str = "race_dt") -> pd.DataFrame:
    """窓 [start, end) の合計 = 累積(endより前) − 累積(startより前)。"""
    return _cum_before(cum, q, keys, end_col) - _cum_before(cum, q, keys, start_col)


def _rate(num, den):
    den = np.asarray(den, dtype=float)
    return np.where(den > 0, np.asarray(num, dtype=float) / np.where(den > 0, den, 1), np.nan)


def _last_n_runs(h: pd.DataFrame, q: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """選手ごとの直近 n 走（レース日より前、走った走のみ）の 2着以内率・平均着順。"""
    runs = h[h["started"] == 1].sort_values(["toban", "date", "race_no"]).copy()
    g = runs.groupby("toban", sort=False)
    runs["k"] = g.cumcount() + 1
    for c in ("top2", "fin", "rank_sum"):
        runs["c_" + c] = g[c].cumsum()
    # 同じ日の最後の走だけ残す（merge_asof で「前日までの最後の走」を引くため）
    last = runs.groupby(["toban", "date"], sort=False).tail(1)[["toban", "date", "k", "c_top2", "c_fin", "c_rank_sum"]]
    left = q[["toban", "race_dt"]].copy()
    left["_i"] = np.arange(len(q))
    left = left.sort_values("race_dt")
    left["toban"] = left["toban"].astype("int64")
    right = last.rename(columns={"date": "race_dt"}).sort_values("race_dt")
    right["toban"] = right["toban"].astype("int64")
    m = pd.merge_asof(left, right, on="race_dt", by="toban", allow_exact_matches=False)
    m["k0"] = (m["k"] - n).astype(float)
    base = runs[["toban", "k", "c_top2", "c_fin", "c_rank_sum"]].rename(
        columns={"k": "k0", "c_top2": "b_top2", "c_fin": "b_fin", "c_rank_sum": "b_rank_sum"})
    base["k0"] = base["k0"].astype(float)
    m = m.merge(base, on=["toban", "k0"], how="left")
    for c in ("top2", "fin", "rank_sum"):
        m["b_" + c] = m["b_" + c].fillna(0)
    cnt = np.minimum(m["k"].fillna(0), n)
    out = pd.DataFrame(np.nan, index=np.arange(len(q)), columns=["f10_top2_rate", "f10_avg_rank"])
    out.loc[m["_i"].to_numpy(), "f10_top2_rate"] = _rate(m["c_top2"] - m["b_top2"], cnt)
    out.loc[m["_i"].to_numpy(), "f10_avg_rank"] = _rate(m["c_rank_sum"] - m["b_rank_sum"], m["c_fin"] - m["b_fin"])
    return out


def add_form(con: sqlite3.Connection, df: pd.DataFrame, history: pd.DataFrame | None = None) -> pd.DataFrame:
    """features.build の結果 df に FORM_FEATURES を足して返す（行の順序は保つ）。足し済みならそのまま返す。"""
    if all(c in df.columns for c in FORM_FEATURES):
        return df
    end = df["race_date"].max()
    h = load_history(con, end) if history is None else history
    if "motor_no" not in df.columns:  # features.build はモーター番号を持たないので番組表から引く
        mo = pd.read_sql_query("SELECT e.race_id, e.boat_no, e.motor_no FROM entries e JOIN races r USING(race_id) "
                               "WHERE r.race_date BETWEEN ? AND ?", con, params=(df["race_date"].min(), end))
        df = df.merge(mo, on=["race_id", "boat_no"], how="left").set_axis(df.index)
    data_start = h["date"].min()
    q = df[["race_date", "venue_code", "toban", "motor_no", "meet_day", "course"]].copy().reset_index(drop=True)
    q["venue_code"] = q["venue_code"].astype(int)
    q["race_dt"] = pd.to_datetime(q["race_date"])
    q["s30"] = q["race_dt"] - pd.Timedelta(days=WIN_30)
    q["s180"] = q["race_dt"] - pd.Timedelta(days=WIN_180)
    q["smeet"] = q["race_dt"] - pd.to_timedelta(q["meet_day"] - 1, unit="D")
    out = pd.DataFrame(index=np.arange(len(q)))

    # 選手の直近30日
    w = _window(_daily_cum(h, ["toban"]), q, ["toban"], "s30")
    ok30 = (q["s30"] >= data_start).to_numpy()
    out["f30_starts"] = np.where(ok30, w["started"], np.nan)
    out["f30_win_rate"] = np.where(ok30, _rate(w["win"], w["started"]), np.nan)
    out["f30_top2_rate"] = np.where(ok30, _rate(w["top2"], w["started"]), np.nan)
    out["f30_avg_rank"] = np.where(ok30, _rate(w["rank_sum"], w["fin"]), np.nan)
    out["f30_avg_st"] = np.where(ok30, _rate(w["st_sum"], w["st_n"]), np.nan)

    # 直近10走
    out = pd.concat([out, _last_n_runs(h, q)], axis=1)

    # 今節（同じ場の、節の初日〜前日）
    q_meet = q.copy()
    q_meet.loc[q_meet["meet_day"].isna(), "smeet"] = pd.NaT
    w = _window(_daily_cum(h, ["toban", "venue_code"]), q_meet, ["toban", "venue_code"], "smeet")
    okm = (q_meet["smeet"] >= data_start).to_numpy()
    out["meet_starts"] = np.where(okm, w["started"], np.nan)
    out["meet_avg_rank"] = np.where(okm, _rate(w["rank_sum"], w["fin"]), np.nan)
    out["meet_top2_rate"] = np.where(okm, _rate(w["top2"], w["started"]), np.nan)

    # 予定コース（展示進入、なければ艇番）での直近180日。過去の本番コース res_course で集計
    hc = h.dropna(subset=["res_course"]).copy()
    hc["course"] = hc["res_course"].astype(int)
    w = _window(_daily_cum(hc, ["toban", "course"]), q, ["toban", "course"], "s180")
    ok180 = (q["s180"] >= data_start).to_numpy()
    out["fc180_starts"] = np.where(ok180, w["started"], np.nan)
    out["fc180_top2_rate"] = np.where(ok180, _rate(w["top2"], w["started"]), np.nan)

    # フライング直近180日
    w = _window(_daily_cum(h, ["toban"]), q, ["toban"], "s180")
    out["f180_flying"] = np.where(ok180, w["flying"], np.nan)

    # モーター直近30日（同じ場・同じ番号）
    hm = h.dropna(subset=["motor_no"])
    w = _window(_daily_cum(hm, ["venue_code", "motor_no"]), q, ["venue_code", "motor_no"], "s30")
    out["m30_starts"] = np.where(ok30, w["started"], np.nan)
    out["m30_top2_rate"] = np.where(ok30, _rate(w["top2"], w["started"]), np.nan)

    res = df.reset_index(drop=True).copy()
    for c in out.columns:
        res[c] = out[c].to_numpy()
    g = res.groupby("race_id")
    res["f30_top2_rank"] = g["f30_top2_rate"].rank(method="min", ascending=False)
    res["f10_top2_rank"] = g["f10_top2_rate"].rank(method="min", ascending=False)
    res["f30_avg_st_rank"] = g["f30_avg_st"].rank(method="min")
    res["meet_avg_rank_rank"] = g["meet_avg_rank"].rank(method="min")
    res["fc180_top2_rank"] = g["fc180_top2_rate"].rank(method="min", ascending=False)
    res["m30_top2_rank"] = g["m30_top2_rate"].rank(method="min", ascending=False)
    res.index = df.index
    return res
