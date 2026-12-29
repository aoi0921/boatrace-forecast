"""実験用（2026-12-21）：本番STの分布モデル（docs/design_multistage_simulation.md 3章②・4章）。

本番の予測（predict.py・sitegen.py）からは呼ばない。台本 scripts/experiment_st*.py だけが使う。

形：本番ST ＝ 中心 m（分位点0.5のモデル）＋ レース共通のずれ c ＋ 艇ごとのずれ s×z
  s ＝ 分位点0.9 − 分位点0.1（その艇のばらつきの大きさ。0.02 未満は 0.02）
  c ＝ そのレースの全艇の残差（本番ST − m）の平均、z ＝（残差 − c）÷ s
  c と z は「まだ見ていない期間の実際の残差」から抜き出す（方式(b)）。風速の区分（〜2m・3〜4m・5m〜・不明）ごとに分けて持つ。
  乱数は全レース共通の一様乱数の並び（同じ乱数の並び）を使う。値はレースの入力だけで決まり、作り直しても一致する。

本番STの扱い（目的変数・過去の集計）
  - F（フライング）は記録どおり負の値（0未満）のまま使う。
  - L（出遅れ）・K（欠場）は ST が無いので、目的変数と ST の平均からは除く（回数は sth_l365 で数える）。
  - S（失格）は ST があれば使う。
  - 過去の集計では外れ値を抑えるため ST を [−0.2, 0.5] に切る（目的変数は切らない）。

過去の集計（sth_*）はすべて「レース日の前日まで」の成立レースだけ（当日の他のレース・そのレース自身は使わない）。
  日ごとの累積の差（style_form.window と同じ）と、走の数での直近N走（form._last_n_runs と同じ作り方）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb

from . import style_form as SF

WIN = 365
CLIP = (-0.2, 0.5)
LATE = 0.20
ALPHAS = (0.1, 0.5, 0.9)
MIN_S = 0.02
K_GRID = [0, 2, 5, 10, 20, 40, 80]

STH_FEATURES = [
    "sth_n365", "sth_mean365", "sth_cn365", "sth_cmean365", "sth_dev365",
    "sth_mean10", "sth_sd10", "sth_mean30", "sth_sd30", "sth_dev30", "sth_rank30", "sth_late30",
    "sth_f365", "sth_l365", "sth_days_f", "sth_meet_n", "sth_meet_mean", "sth_cmean_rel", "sth_dev30_rel",
]
# STモデルの入力（features.build の列＋sth_*）。どれもレース前に分かる値か前日までの集計
BASE_INPUTS = [
    "course", "boat_no", "venue_code", "race_no", "meet_day", "is_final_day", "grade", "race_type",
    "bi_weather", "bi_wind_dir", "bi_wind_speed_m", "bi_wave_cm", "class_rank", "age", "weight_kg",
    "nat_win_rate", "motor_2rate", "exhibition_time", "ex_time_rank", "bi_exhibit_st", "st_rank",
    "p_avg_st", "pc_avg_st", "f30_avg_st", "f30_avg_st_rank", "f180_flying",
]
ST_INPUTS = BASE_INPUTS + STH_FEATURES
ST_CATS = ["venue_code", "grade", "race_type", "bi_weather", "bi_wind_dir"]
# シミュレーションの要約（下流のモデルに足す列）
SIM_FEATURES = [
    "sts_center", "sts_spread", "sts_center_rel", "sts_p_in05", "sts_p_in10", "sts_p_inslow10", "sts_p_out10",
    "sts_p_c1_05", "sts_p_c1_10", "sts_race_c1_beaten10", "sts_e_rank", "sts_p_top", "sts_p_f",
]


# ---------------------------------------------------------------- 履歴
def load_history(con, end: str, start: str = "0000-00-00") -> pd.DataFrame:
    """start〜end の成立レースの全走と、ST の集計に使う印。"""
    h = pd.read_sql_query(
        "SELECT r.race_id, r.race_date, r.race_no, r.venue_code, e.toban, e.res_course, e.res_st, e.res_rank, "
        "e.res_rank_text FROM entries e JOIN races r USING(race_id) "
        "WHERE r.res_status = '成立' AND r.race_date BETWEEN ? AND ?", con, params=(start, end))
    txt = h["res_rank_text"].fillna("").str.strip()
    h["date"] = pd.to_datetime(h["race_date"])
    h["venue_code"] = h["venue_code"].astype(int)
    started = h["res_rank"].notna() | txt.str[0].isin(["F", "L", "S"])
    ok = started & h["res_st"].notna()
    h["st_ok"] = ok.astype(int)
    st = h["res_st"].clip(*CLIP).where(ok)
    h["st_sum"] = st.fillna(0.0)
    h["st_sq"] = (st ** 2).fillna(0.0)
    h["flying"] = txt.str.startswith("F").astype(int)
    h["lstart"] = txt.str.startswith("L").astype(int)
    h["late"] = (ok & (st >= LATE)).astype(int)
    g = st.groupby(h["race_id"])
    n_ok = g.transform("count")
    dev = (st - g.transform("mean")).where(n_ok >= 4)
    h["dev_ok"] = dev.notna().astype(int)
    h["dev_sum"] = dev.fillna(0.0)
    rk = st.groupby(h["race_id"]).rank(method="average")
    h["nrank"] = ((rk - 1) / (n_ok - 1)).where(n_ok >= 4).fillna(0.0)
    h["rank_ok"] = h["dev_ok"]
    h["one"] = 1
    return h


def _query(df: pd.DataFrame) -> pd.DataFrame:
    q = df[["race_id", "race_date", "venue_code", "toban", "course", "meet_day"]].copy().reset_index(drop=True)
    for c in ("venue_code", "toban", "course"):
        q[c] = pd.to_numeric(q[c].astype(str), errors="coerce")
    q["race_dt"] = pd.to_datetime(q["race_date"])
    q["s365"] = q["race_dt"] - pd.Timedelta(days=WIN)
    q["smeet"] = q["race_dt"] - pd.to_timedelta(pd.to_numeric(q["meet_day"], errors="coerce") - 1, unit="D")
    q["one"] = 1
    return q


def _last_n(runs: pd.DataFrame, q: pd.DataFrame, n: int, cols: list[str]) -> pd.DataFrame:
    """選手ごとの直近 n 走（レース日より前、ST のある走）の cols の合計と走数（form._last_n_runs と同じ作り方）。"""
    r = runs[["toban", "date"] + cols].copy()
    g = r.groupby("toban", sort=False)
    r["k"] = (g.cumcount() + 1).astype(float)
    cc = g[cols].cumsum()
    for c in cols:
        r["c_" + c] = cc[c]
    last = r.groupby(["toban", "date"], sort=False).tail(1)[["toban", "date", "k"] + ["c_" + c for c in cols]]
    left = q[["toban", "race_dt"]].copy()
    left["_i"] = np.arange(len(q))
    left = left.dropna(subset=["toban"]).sort_values("race_dt")
    left["toban"] = left["toban"].astype("int64")
    right = last.rename(columns={"date": "race_dt"}).sort_values("race_dt")
    right["toban"] = right["toban"].astype("int64")
    m = pd.merge_asof(left, right, on="race_dt", by="toban", allow_exact_matches=False)
    m["k0"] = m["k"] - n
    base = r[["toban", "k"] + ["c_" + c for c in cols]].rename(
        columns={"k": "k0", **{"c_" + c: "b_" + c for c in cols}})
    base["toban"] = base["toban"].astype("int64")
    m = m.merge(base, on=["toban", "k0"], how="left")
    out = pd.DataFrame(np.nan, index=np.arange(len(q)), columns=["cnt"] + cols)
    idx = m["_i"].to_numpy()
    out.loc[idx, "cnt"] = np.minimum(m["k"].fillna(0).to_numpy(), n)
    for c in cols:
        out.loc[idx, c] = (m["c_" + c] - m["b_" + c].fillna(0)).to_numpy()
    out["cnt"] = out["cnt"].fillna(0)
    return out


def counts(df: pd.DataFrame, h: pd.DataFrame) -> pd.DataFrame:
    """df（1行＝1艇×1レース）の各行の、前日までの ST の集計（回数と合計。率にする前の値）。"""
    q = _query(df)
    hs = h[h["st_ok"] == 1]
    out = {}
    vals = ["st_ok", "st_sum", "dev_ok", "dev_sum", "flying", "lstart"]
    w = SF.window(h, q, ["toban"], vals)
    for c in vals:
        out[f"n_{c}"] = w[c].to_numpy()
    hc = hs.dropna(subset=["res_course"]).copy()
    hc["course"] = hc["res_course"].astype(int)
    w = SF.window(hc, q, ["toban", "course"], ["st_ok", "st_sum"])
    out["c_st_ok"], out["c_st_sum"] = w["st_ok"].to_numpy(), w["st_sum"].to_numpy()
    w = SF.window(hc, q, ["course"], ["st_ok", "st_sum"])         # 全選手×コース（寄せる先）
    out["pc_st_ok"], out["pc_st_sum"] = w["st_ok"].to_numpy(), w["st_sum"].to_numpy()
    w = SF.window(hs, q, ["one"], ["st_ok", "st_sum"])             # 全選手（寄せる先）
    out["pa_st_ok"], out["pa_st_sum"] = w["st_ok"].to_numpy(), w["st_sum"].to_numpy()
    runs = hs.sort_values(["toban", "date", "race_no"])
    for n in (10, 30):
        cols = ["st_sum", "st_sq"] + (["dev_ok", "dev_sum", "rank_ok", "nrank", "late"] if n == 30 else [])
        ln = _last_n(runs, q, n, cols)
        out[f"l{n}_cnt"] = ln["cnt"].to_numpy()
        for c in cols:
            out[f"l{n}_{c}"] = ln[c].to_numpy()
    # 今節（同じ場の、節の初日〜前日）
    cum = SF._cum(hs, ["toban", "venue_code"], ["st_ok", "st_sum"])
    mt = SF._before(cum, q, ["toban", "venue_code"], "race_dt", ["st_ok", "st_sum"]) - \
        SF._before(cum, q, ["toban", "venue_code"], "smeet", ["st_ok", "st_sum"])
    okm = q["smeet"].notna().to_numpy()
    out["m_st_ok"] = np.where(okm, mt[:, 0], np.nan)
    out["m_st_sum"] = np.where(okm, mt[:, 1], np.nan)
    # 直近のF からの日数（前日まで）
    f = h[h["flying"] == 1][["toban", "date"]].drop_duplicates().rename(columns={"date": "race_dt"})
    f["fdate"] = f["race_dt"]
    f["toban"] = f["toban"].astype("int64")
    left = q[["toban", "race_dt"]].copy()
    left["_i"] = np.arange(len(q))
    left = left.dropna(subset=["toban"]).sort_values("race_dt")
    left["toban"] = left["toban"].astype("int64")
    m = pd.merge_asof(left, f.sort_values("race_dt"), on="race_dt", by="toban", allow_exact_matches=False)
    days = np.full(len(q), np.nan)
    days[m["_i"].to_numpy()] = (m["race_dt"] - m["fdate"]).dt.days.to_numpy(float)
    out["days_f"] = days
    o = pd.DataFrame(out)
    o["race_id"] = q["race_id"].to_numpy()
    return o


def _div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(all="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def rates(cn: pd.DataFrame, k: dict) -> pd.DataFrame:
    """回数（counts の戻り値）と寄せの強さ k（{"all","course","dev"}）から sth_* を作る（6行ずつ1レースの並び）。"""
    r = pd.DataFrame(index=cn.index)
    pa = _div(cn["pa_st_sum"], cn["pa_st_ok"])
    pc = _div(cn["pc_st_sum"], cn["pc_st_ok"])
    with np.errstate(all="ignore"):
        r["sth_n365"] = cn["n_st_ok"]
        r["sth_mean365"] = (cn["n_st_sum"] + np.nan_to_num(pa) * k["all"]) / (cn["n_st_ok"] + k["all"])
        r["sth_cn365"] = cn["c_st_ok"]
        r["sth_cmean365"] = np.where(np.isnan(pc), np.nan,
                                     (cn["c_st_sum"] + np.nan_to_num(pc) * k["course"]) / (cn["c_st_ok"] + k["course"]))
        r["sth_dev365"] = cn["n_dev_sum"] / (cn["n_dev_ok"] + k["dev"])
        for n in (10, 30):
            c = cn[f"l{n}_cnt"].to_numpy(float)
            mu = _div(cn[f"l{n}_st_sum"], c)
            var = _div(cn[f"l{n}_st_sq"], c) - mu ** 2
            r[f"sth_mean{n}"] = mu
            r[f"sth_sd{n}"] = np.where(c >= 3, np.sqrt(np.clip(var, 0, None) * c / np.maximum(c - 1, 1)), np.nan)
        r["sth_dev30"] = _div(cn["l30_dev_sum"], cn["l30_dev_ok"])
        r["sth_rank30"] = _div(cn["l30_nrank"], cn["l30_rank_ok"])
        r["sth_late30"] = _div(cn["l30_late"], cn["l30_cnt"])
    r["sth_f365"] = cn["n_flying"]
    r["sth_l365"] = cn["n_lstart"]
    r["sth_days_f"] = cn["days_f"]
    r["sth_meet_n"] = cn["m_st_ok"]
    r["sth_meet_mean"] = _div(cn["m_st_sum"], cn["m_st_ok"])
    n = len(cn) // 6
    for src, dst in (("sth_cmean365", "sth_cmean_rel"), ("sth_dev30", "sth_dev30_rel")):
        v = r[src].to_numpy(float).reshape(n, 6)
        with np.errstate(all="ignore"):
            r[dst] = (v - np.nanmean(v, 1, keepdims=True)).reshape(-1)
    return r[STH_FEATURES].astype(np.float32)


# ---------------------------------------------------------------- STモデルの行列
def cat_vocab(df: pd.DataFrame) -> dict:
    """カテゴリの番号の付け方（学習の表から決めて保存し、作り直しでも同じ番号を使う）。"""
    return {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in ST_CATS}


def matrix(df: pd.DataFrame, sth: pd.DataFrame, vocab: dict) -> np.ndarray:
    X = np.empty((len(df), len(ST_INPUTS)), np.float32)
    for j, c in enumerate(ST_INPUTS):
        if c in ST_CATS:
            m = {v: i for i, v in enumerate(vocab[c])}
            X[:, j] = df[c].astype(str).map(m).to_numpy(float)
        elif c in STH_FEATURES:
            X[:, j] = sth[c].to_numpy(np.float32)
        else:
            X[:, j] = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float32)
    return X


def fit_q(X, y, alpha, params, Xv=None, yv=None, rounds=3000):
    p = dict(params, objective="quantile", alpha=alpha, metric="quantile")
    cat_idx = [ST_INPUTS.index(c) for c in ST_CATS]
    dtr = lgb.Dataset(X, y, feature_name=ST_INPUTS, categorical_feature=cat_idx, free_raw_data=True)
    if Xv is None:
        return lgb.train(p, dtr, num_boost_round=rounds)
    dva = lgb.Dataset(Xv, yv, reference=dtr)
    return lgb.train(p, dtr, num_boost_round=rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def pinball(y, q, alpha) -> float:
    d = np.asarray(y, float) - np.asarray(q, float)
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


# ---------------------------------------------------------------- 残差の分布（方式(b)）とシミュレーション
def wind_bin(speed) -> np.ndarray:
    s = np.asarray(speed, float)
    return np.select([s <= 2, s <= 4, s > 4], [0, 1, 2], 3).astype(int)


def make_pools(st, q, race_idx, wbin, decompose: bool = True, min_n: int = 2000) -> dict:
    """実際の本番ST st（ある艇だけ）と予測 q（(行,3) の 0.1/0.5/0.9）から、風の区分ごとの c と z の並び（小さい順）。
    decompose=False は比べるための作り方（レース共通を分けず、残差÷s をそのまま艇ごとに独立に抜く）。"""
    st, race_idx, wbin = np.asarray(st, float), np.asarray(race_idx), np.asarray(wbin)
    e = st - q[:, 1]
    s = np.maximum(q[:, 2] - q[:, 0], MIN_S)
    if decompose:
        dfr = pd.DataFrame({"r": race_idx, "e": e})
        g = dfr.groupby("r")["e"]
        cnt = g.transform("count").to_numpy()
        c_row = g.transform("mean").to_numpy()
        ok = cnt >= 4
        z = (e - c_row)[ok] / s[ok]
        zb = wbin[ok]
        first = ~pd.Series(race_idx[ok]).duplicated().to_numpy()
        c, cb = c_row[ok][first], wbin[ok][first]
    else:
        z, zb = e / s, wbin
        c, cb = np.zeros(1), np.zeros(1, int)
    pools = {"all": (np.sort(z).astype(np.float32), np.sort(c).astype(np.float32))}
    for b in range(4):
        zz, cc = z[zb == b], c[cb == b]
        if decompose and len(zz) >= min_n and len(cc) >= min_n // 6:
            pools[b] = (np.sort(zz).astype(np.float32), np.sort(cc).astype(np.float32))
        else:
            pools[b] = pools["all"]
    pools["n"] = {"z": int(len(z)), "c": int(len(c)), "by_bin": {b: int((zb == b).sum()) for b in range(4)}}
    return pools


def uniforms(n_draw: int, seed: int = 20261221):
    """全レース共通の一様乱数（同じ乱数の並び）。U: (N,6) 艇の位置ごと、Uc: (N,) レース共通。"""
    rng = np.random.default_rng(seed)
    return rng.random((n_draw, 6)), rng.random(n_draw)


def course_index(course: np.ndarray) -> np.ndarray:
    """(n,6) の展示コース → (n,8) コースごとの艇の位置（無ければ −1。同じコースが2艇なら艇番の若い方。0・7 は番兵）。"""
    n = len(course)
    out = np.full((n, 8), -1, int)
    r = np.arange(n)
    for b in range(5, -1, -1):
        out[r, np.clip(course[:, b], 0, 7)] = b
    out[:, 0] = -1
    out[:, 7] = -1
    return out


def simulate(q: np.ndarray, course: np.ndarray, wbin: np.ndarray, pools: dict, U, Uc, chunk: int = 150) -> np.ndarray:
    """q (n,6,3)、course (n,6)、wbin (n,) → (n,6,len(SIM_FEATURES)) の要約（float32）。"""
    n, N = len(q), len(U)
    m, s = q[:, :, 1], np.maximum(q[:, :, 2] - q[:, :, 0], MIN_S)
    out = np.full((n, 6, len(SIM_FEATURES)), np.nan, np.float32)
    out[:, :, 0] = m
    out[:, :, 1] = s
    out[:, :, 2] = m - m.mean(1, keepdims=True)
    ci = course_index(course)
    cpos = np.clip(course, 1, 6)
    draws = {}
    for b in range(4):
        pz, pc = pools[b]
        draws[b] = (pz[np.minimum((U * len(pz)).astype(int), len(pz) - 1)],
                    pc[np.minimum((Uc * len(pc)).astype(int), len(pc) - 1)])
    for s0 in range(0, n, chunk):
        sl = slice(s0, min(s0 + chunk, n))
        r = np.arange(sl.start, sl.stop)
        z = np.stack([draws[b][0] for b in wbin[sl]])                 # (r,N,6)
        c = np.stack([draws[b][1] for b in wbin[sl]])                 # (r,N)
        ST = m[sl, None, :] + c[:, :, None] + s[sl, None, :] * z      # (r,N,6)
        pad = np.concatenate([ST, np.full(ST.shape[:2] + (1,), np.nan, np.float32)], 2)   # 位置6＝空
        cidx = np.where(ci[sl] < 0, 6, ci[sl])                         # (r,8)
        byc = np.take_along_axis(pad, np.broadcast_to(cidx[:, None, :], (len(r), N, 8)), 2)   # (r,N,8)
        cp = cpos[sl]
        inner = np.take_along_axis(byc, np.broadcast_to((cp - 1)[:, None, :], ST.shape), 2)
        outer = np.take_along_axis(byc, np.broadcast_to((cp + 1)[:, None, :], ST.shape), 2)
        c1 = byc[:, :, 1:2]
        has_in = ~np.isnan(inner[:, 0, :])
        has_out = ~np.isnan(outer[:, 0, :])
        has_c1 = (~np.isnan(c1[:, 0, :])) & (cp != 1)
        with np.errstate(invalid="ignore"):
            f = {
                "sts_p_in05": (ST <= inner - 0.05).mean(1), "sts_p_in10": (ST <= inner - 0.10).mean(1),
                "sts_p_inslow10": (ST >= inner + 0.10).mean(1), "sts_p_out10": (outer <= ST - 0.10).mean(1),
                "sts_p_c1_05": (ST <= c1 - 0.05).mean(1), "sts_p_c1_10": (ST <= c1 - 0.10).mean(1),
            }
            others = np.where(cp[:, None, :] >= 2, ST, np.inf).min(2)    # 2〜6コースの最速
            beat = (others <= byc[:, :, 1] - 0.10).mean(1)
        f["sts_p_in05"][~has_in] = np.nan
        f["sts_p_in10"][~has_in] = np.nan
        f["sts_p_inslow10"][~has_in] = np.nan
        f["sts_p_out10"][~has_out] = np.nan
        f["sts_p_c1_05"][~has_c1] = np.nan
        f["sts_p_c1_10"][~has_c1] = np.nan
        beat = np.where(ci[sl, 1] < 0, np.nan, beat)
        f["sts_race_c1_beaten10"] = np.repeat(beat[:, None], 6, 1)
        rank = (ST[:, :, :, None] > ST[:, :, None, :]).sum(3) + 1      # (r,N,6)
        f["sts_e_rank"] = rank.mean(1)
        f["sts_p_top"] = (rank == 1).mean(1)
        f["sts_p_f"] = (ST < 0).mean(1)
        for j, name in enumerate(SIM_FEATURES):
            if name in f:
                out[sl, :, j] = f[name]
    return out


def pair_probs(q: np.ndarray, course: np.ndarray, wbin: np.ndarray, pools: dict, U, Uc, chunk: int = 150) -> dict:
    """評価用：隣（内側）・1コースより 0.05/0.10 秒以上早い確率だけを返す（simulate と同じ）。"""
    sim = simulate(q, course, wbin, pools, U, Uc, chunk)
    return {k: sim[:, :, SIM_FEATURES.index(k)] for k in ("sts_p_in05", "sts_p_in10", "sts_p_c1_05", "sts_p_c1_10")}
