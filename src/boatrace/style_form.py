"""実験用（2026-12-15）：勝ち方の型と、隣の艇との関係の特徴量。本番の features.FEATURES には入れない（STYLE_FEATURES）。

すべて「レース日の前日まで」の過去レース（res_status='成立'）の結果だけから作る。当日の他のレースは使わない。
過去レースの決まり手（races.res_technique）・本番の進入（res_course）・着順は「過去のレースの集計」にだけ使う。
作り方は form.py と同じ：キーごとに日ごとの集計 → 累積和 → merge_asof(allow_exact_matches=False) で
「レース日より前の最新の累積」を引き、窓 [D-365, D-1] の回数 = 累積(Dより前) − 累積(D-365より前)。
データの最古日（2023-11-07）より前は数えられないため、学習期間の初めは窓が短い（回数が少ないだけで、値は空にしない）。

少ない出走数の割合のぶれを抑えるため、経験ベイズで全体の平均へ引き寄せる：
  率 = (回数 + 事前の平均 × k) / (出走 + k)
  事前の平均＝同じ窓（前日までの365日）の「全選手の同じコース」の率（毎日その時点までの値なので未来を含まない）。
  k は学習期間の行だけで、その行の実際の結果に対する対数尤度が最大になる値を選ぶ（choose_k）。

選手×予定コース（展示進入、なければ艇番。features._course_stats と同じ）の直近365日：
  sf_n          出走数
  sf_win        1着率
  sf_nige/sashi/makuri/mz/nuki  その決まり手で1着になった率（mz＝まくり差し、nuki＝抜き・恵まれ）
  sf_beaten     1着以外で、勝った艇の決まり手が 差し・まくり・まくり差し だった率（1コースなら「攻められて負けた率」）
  sf_sec_nige   2着で、1着が逃げだった率（内の艇の逃げを許して2着）
選手の2〜6コース全体の直近365日：sa_n、sa_makuri（まくり＋まくり差しで1着の率）、sa_sashi（差しで1着の率）
隣の艇との関係（同じレースの予定コースで並べる）：
  rel_in_exst   自分の展示ST − 内側の艇の展示ST（1コースは空）
  rel_in_avgst  自分の直近30日の平均ST − 内側の艇の値
  rel_in_extime 自分の展示タイム − 内側の艇の値
  rel_in_win    内側の艇のコース別1着率（sf_win）
  rel_out_att   外側の艇の攻め（sf_makuri＋sf_mz）。6コースは空
  rel_own_x_out 自分の1着率 × 外側の艇の攻め
  race_c1_nige  1コースの艇の逃げ率（6艇に同じ値）
  race_c1_beat  1コースの艇の「攻められて負けた率」
  race_c23_att  2・3コースの艇の攻め（差し＋まくり＋まくり差し）の合計
  race_c1_x_att 1コースの逃げ率 ×（1 − race_c23_att）
場×風（レース前の風向・風速。過去レースの集計は直前情報の風向・風速）：
  vw_win        場×風向（16方位を8つに）×風速（〜2m・3〜4m・5m〜）×予定コースの直近365日の1着率（場×コースの率へ引き寄せ）
  vw_diff       vw_win − 場×コースの直近365日の1着率
"""
import sqlite3

import numpy as np
import pandas as pd

WIN_DAYS = 365
K_GRID = [2, 5, 10, 20, 40, 80]
TECH = {"逃げ": "nige", "差し": "sashi", "まくり": "makuri", "まくり差し": "mz", "抜き": "nuki", "恵まれ": "nuki"}
SF_RATES = ["sf_win", "sf_nige", "sf_sashi", "sf_makuri", "sf_mz", "sf_nuki", "sf_beaten", "sf_sec_nige"]
SA_RATES = ["sa_makuri", "sa_sashi"]
REL = ["rel_in_exst", "rel_in_avgst", "rel_in_extime", "rel_in_win", "rel_out_att", "rel_own_x_out",
       "race_c1_nige", "race_c1_beat", "race_c23_att", "race_c1_x_att"]
WIND = ["vw_win", "vw_diff"]
STYLE_FEATURES = ["sf_n"] + SF_RATES + ["sa_n"] + SA_RATES + REL + WIND
# 率 → (分子の列, 分母の列)
_NUM = {"sf_win": "win", "sf_nige": "w_nige", "sf_sashi": "w_sashi", "sf_makuri": "w_makuri", "sf_mz": "w_mz",
        "sf_nuki": "w_nuki", "sf_beaten": "beaten", "sf_sec_nige": "sec_nige", "sa_makuri": "w_att", "sa_sashi": "w_sashi"}


# ---------------------------------------------------------------- 履歴
def load_history(con: sqlite3.Connection, end: str) -> pd.DataFrame:
    """end 日までの成立レースの全走と、数え方の印（form.load_history と同じ数え方＋決まり手・風）。"""
    h = pd.read_sql_query(
        "SELECT r.race_date, r.race_id, r.venue_code, r.res_technique, r.bi_wind_dir, r.bi_wind_speed_m, "
        "e.toban, e.res_rank, e.res_rank_text, e.res_course FROM entries e JOIN races r USING(race_id) "
        "WHERE r.res_status = '成立' AND r.race_date <= ?", con, params=(end,))
    txt = h["res_rank_text"].fillna("").str.strip()
    h["date"] = pd.to_datetime(h["race_date"])
    h["started"] = (h["res_rank"].notna() | txt.str[0].isin(["F", "L", "S"])).astype(int)
    h["win"] = (h["res_rank"] == 1).astype(int)
    tech = h["res_technique"].map(TECH)
    for t in ("nige", "sashi", "makuri", "mz", "nuki"):
        h[f"w_{t}"] = (h["win"].astype(bool) & (tech == t)).astype(int)
    h["w_att"] = h["w_makuri"] + h["w_mz"]
    h["beaten"] = (h["started"].astype(bool) & (h["win"] == 0) & tech.isin(["sashi", "makuri", "mz"])).astype(int)
    h["sec_nige"] = ((h["res_rank"] == 2) & (tech == "nige")).astype(int)
    h["dir8"] = wind_dir8(h["bi_wind_dir"])
    h["spd3"] = wind_spd3(h["bi_wind_speed_m"])
    return h


def wind_dir8(d) -> pd.Series:
    """風向アイコン 1〜16（16方位）を隣どうし2つずつまとめて 1〜8、17（無風）は 0、空は空。"""
    d = pd.to_numeric(pd.Series(d), errors="coerce")
    return pd.Series(np.where(d == 17, 0, np.ceil(d / 2)), index=d.index)


def wind_spd3(s) -> pd.Series:
    s = pd.to_numeric(pd.Series(s), errors="coerce")
    return pd.Series(np.select([s <= 2, s <= 4, s > 4], [0, 1, 2], np.nan), index=s.index)


# ---------------------------------------------------------------- 窓の回数（form.py と同じ作り方を、列を選べるようにしたもの）
def _cum(h: pd.DataFrame, keys: list[str], vals: list[str]) -> pd.DataFrame:
    d = h.groupby(keys + ["date"], sort=False)[vals].sum().reset_index().sort_values(keys + ["date"])
    d[vals] = d.groupby(keys, sort=False)[vals].cumsum()
    return d


def _before(cum, q, keys, at, vals) -> np.ndarray:
    """q の各行について、日付 q[at] より『前』（同じ日は含まない）の最新の累積。無ければ 0。"""
    left = q[keys + [at]].copy()
    left["_i"] = np.arange(len(q))
    left = left.dropna(subset=keys + [at]).sort_values(at)
    right = cum.rename(columns={"date": at}).sort_values(at)
    for k in keys:
        left[k] = left[k].astype("int64")
        right[k] = right[k].astype("int64")
    m = pd.merge_asof(left, right, on=at, by=keys, direction="backward", allow_exact_matches=False)
    out = np.zeros((len(q), len(vals)))
    out[m["_i"].to_numpy()] = m[vals].fillna(0).to_numpy()
    return out


def window(h, q, keys, vals) -> pd.DataFrame:
    """q の各行の窓 [race_dt − 365日, race_dt) の合計。キーが空の行は 0。"""
    c = _cum(h.dropna(subset=keys), keys, vals)
    w = _before(c, q, keys, "race_dt", vals) - _before(c, q, keys, "s365", vals)
    return pd.DataFrame(w, columns=vals)


def shrink(num, den, prior, k):
    num, den, prior = (np.asarray(x, dtype=float) for x in (num, den, prior))
    return (num + np.nan_to_num(prior) * k) / (den + k)


# ---------------------------------------------------------------- 本体
_SF_VALS = ["started", "win", "w_nige", "w_sashi", "w_makuri", "w_mz", "w_nuki", "beaten", "sec_nige"]


def counts(df: pd.DataFrame, h: pd.DataFrame) -> pd.DataFrame:
    """df（1行＝1艇×1レース。race_date, venue_code, toban, course, bi_wind_dir, bi_wind_speed_m）の窓の回数と事前の平均。"""
    q = df[["race_date", "venue_code", "toban", "course"]].copy().reset_index(drop=True)
    q["venue_code"] = q["venue_code"].astype(int)
    q["course"] = q["course"].astype(int)
    q["race_dt"] = pd.to_datetime(q["race_date"])
    q["s365"] = q["race_dt"] - pd.Timedelta(days=WIN_DAYS)
    q["dir8"] = wind_dir8(df["bi_wind_dir"].astype(float).to_numpy()).to_numpy()
    q["spd3"] = wind_spd3(df["bi_wind_speed_m"].to_numpy()).to_numpy()
    hc = h.dropna(subset=["res_course"]).copy()
    hc["course"] = hc["res_course"].astype(int)
    out = {}
    w = window(hc, q, ["toban", "course"], _SF_VALS)          # 選手×コース
    p = window(hc, q, ["course"], _SF_VALS)                   # 全選手×コース（事前の平均）
    for c in _SF_VALS:
        out[f"n_{c}"], out[f"p_{c}"] = w[c].to_numpy(), p[c].to_numpy()
    ha = hc[hc["course"] >= 2].copy()
    ha["one"] = 1
    w = window(ha, q, ["toban"], ["started", "w_att", "w_sashi"])
    out["a_started"], out["a_w_att"], out["a_w_sashi"] = (w[c].to_numpy() for c in ("started", "w_att", "w_sashi"))
    # 2〜6コース全体の事前の平均（全選手）：キーなしの窓
    q1 = q.assign(one=1)
    pa = window(ha, q1, ["one"], ["started", "w_att", "w_sashi"])
    out["pa_started"], out["pa_w_att"], out["pa_w_sashi"] = (pa[c].to_numpy() for c in ("started", "w_att", "w_sashi"))
    # 場×風×コース、場×コース
    hw = hc[hc["started"] == 1]
    w = window(hw, q, ["venue_code", "dir8", "spd3", "course"], ["started", "win"])
    v = window(hw, q, ["venue_code", "course"], ["started", "win"])
    out["vw_started"], out["vw_win"] = w["started"].to_numpy(), w["win"].to_numpy()
    out["v_started"], out["v_win"] = v["started"].to_numpy(), v["win"].to_numpy()
    out["has_wind"] = (q["dir8"].notna() & q["spd3"].notna()).to_numpy()
    return pd.DataFrame(out)


def rates(cn: pd.DataFrame, k: dict) -> pd.DataFrame:
    """回数（counts の戻り値）と k から、引き寄せた率を作る。"""
    r = pd.DataFrame(index=cn.index)
    r["sf_n"] = cn["n_started"]
    for name in SF_RATES:
        col = _NUM[name]
        prior = cn[f"p_{col}"] / cn["p_started"].replace(0, np.nan)
        r[name] = shrink(cn[f"n_{col}"], cn["n_started"], prior, k[name])
    r["sa_n"] = cn["a_started"]
    for name, col in (("sa_makuri", "w_att"), ("sa_sashi", "w_sashi")):
        prior = cn[f"pa_{col}"] / cn["pa_started"].replace(0, np.nan)
        r[name] = shrink(cn[f"a_{col}"], cn["a_started"], prior, k[name])
    vprior = cn["v_win"] / cn["v_started"].replace(0, np.nan)
    r["vw_win"] = shrink(cn["vw_win"], cn["vw_started"], vprior, k["vw_win"])
    r["vw_win"] = np.where(np.isnan(vprior) | ~cn["has_wind"].to_numpy(bool), np.nan, r["vw_win"])
    r["vw_diff"] = r["vw_win"] - vprior
    return r


def outcome_targets(df: pd.DataFrame, tech: pd.Series) -> dict:
    """choose_k 用：その行の実際の結果（学習期間の行だけで使う。特徴量には入れない）。"""
    rank = df["res_rank"].to_numpy()
    t = tech.map(TECH).to_numpy()
    win = rank == 1
    att = np.isin(t, ["sashi", "makuri", "mz"])
    return {"sf_win": win, "sf_nige": win & (t == "nige"), "sf_sashi": win & (t == "sashi"),
            "sf_makuri": win & (t == "makuri"), "sf_mz": win & (t == "mz"), "sf_nuki": win & (t == "nuki"),
            "sf_beaten": (~win) & att, "sf_sec_nige": (rank == 2) & (t == "nige"),
            "sa_makuri": win & np.isin(t, ["makuri", "mz"]), "sa_sashi": win & (t == "sashi"), "vw_win": win}


def choose_k(cn: pd.DataFrame, y: dict, rows: np.ndarray, course: np.ndarray) -> dict:
    """学習期間の行（rows）だけで、各率の k を対数尤度が最大になる値に決める。
    sa_* は2〜6コースの行だけで評価する。"""
    best = {}
    for name in SF_RATES + SA_RATES + ["vw_win"]:
        ll = {}
        for k in K_GRID:
            r = rates(cn, {n: k for n in SF_RATES + SA_RATES + ["vw_win"]})[name].to_numpy()
            ok = rows & ~np.isnan(r) & ((course >= 2) if name.startswith("sa_") else True)
            p = np.clip(r[ok], 1e-4, 1 - 1e-4)
            yy = y[name][ok]
            ll[k] = float(np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p)))
        best[name] = max(ll, key=ll.get)
    return best


def relations(df: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    """同じレースの6艇を予定コースで並べ、内側・外側の艇との比較を作る（df と r は同じ行の並び。6行ずつ1レース）。"""
    n = len(df) // 6
    c = df["course"].to_numpy(dtype=int).reshape(n, 6)
    col = lambda x: np.asarray(x, dtype=float).reshape(n, 6)  # noqa: E731
    vals = {"exst": col(df["bi_exhibit_st"]), "avgst": col(df["f30_avg_st"]), "extime": col(df["exhibition_time"]),
            "win": col(r["sf_win"]), "att": col(r["sf_makuri"]) + col(r["sf_mz"]), "nige": col(r["sf_nige"]),
            "beat": col(r["sf_beaten"]), "att3": col(r["sf_sashi"]) + col(r["sf_makuri"]) + col(r["sf_mz"])}
    # コース → そのコースの艇の値（同じコースが2艇あるときは艇番の若い方）
    by_c = {}
    rows = np.arange(n)
    for name, v in vals.items():
        m = np.full((n, 8), np.nan)   # 0〜7（0 と 7 は番兵）
        for b in range(5, -1, -1):
            m[rows, c[:, b]] = v[:, b]
        by_c[name] = m
    o = {}
    inner = lambda name: by_c[name][rows[:, None], np.clip(c - 1, 0, 7)]  # noqa: E731
    outer = lambda name: by_c[name][rows[:, None], np.clip(c + 1, 0, 7)]  # noqa: E731
    o["rel_in_exst"] = vals["exst"] - inner("exst")
    o["rel_in_avgst"] = vals["avgst"] - inner("avgst")
    o["rel_in_extime"] = vals["extime"] - inner("extime")
    o["rel_in_win"] = inner("win")
    o["rel_out_att"] = outer("att")
    o["rel_own_x_out"] = vals["win"] * o["rel_out_att"]
    c1n, c1b = by_c["nige"][:, 1], by_c["beat"][:, 1]
    c23 = np.nansum(np.stack([by_c["att3"][:, 2], by_c["att3"][:, 3]]), axis=0)
    o["race_c1_nige"] = np.repeat(c1n[:, None], 6, 1)
    o["race_c1_beat"] = np.repeat(c1b[:, None], 6, 1)
    o["race_c23_att"] = np.repeat(c23[:, None], 6, 1)
    o["race_c1_x_att"] = np.repeat((c1n * (1 - c23))[:, None], 6, 1)
    return pd.DataFrame({k: v.reshape(-1) for k, v in o.items()}, index=df.index)


def add_style(df: pd.DataFrame, h: pd.DataFrame, k: dict) -> pd.DataFrame:
    """df（6行ずつ1レース、艇番順）に STYLE_FEATURES を足して返す。k は choose_k の値。"""
    cn = counts(df, h)
    r = rates(cn, k)
    r.index = df.index
    out = df.copy()
    for c in r.columns:
        out[c] = r[c].to_numpy()
    rel = relations(out, r)
    for c in rel.columns:
        out[c] = rel[c].to_numpy()
    return out
