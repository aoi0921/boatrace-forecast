"""選手の決まり手の傾向の特徴量（TECH_FEATURES、18個）。2026-12-18 実験（scripts/experiment_technique.py）から移したもの。

本番の features.FEATURES には入れない。モデルの meta.json の features に TECH_FEATURES の列があるときだけ、
features.build(..., technique=True) で計算する（今の本番モデルの予測は変わらない）。

データリーク対策：
- 過去の結果は「レース日の前日まで・直近365日」（窓 [D−365, D−1]）の成立レースだけを数える。
  当日の他のレース・そのレース自身の結果（res_ の列）は使わない（style_form.window：同じ日は含めない）。
- 数える側（過去のレース）は本番の進入 res_course、引く側（このレース）は展示の進入 course
  （features.py と同じ。なければ艇番）。数え方（出走・1着）は form.py と同じ。

列（率はすべて (回数 + k × 全体の率) / (出走 + k)。全体の率＝同じ窓の「全選手・同じコース」の率）
  選手×コース: tk_n（出走数）, tk_nige・tk_miss（1コースのみ：逃げで1着／1着を逃した）,
               tk_makuri・tk_sashi・tk_mz（2〜6コースのみ：その決まり手で1着）, tk_att（その3つの合計）,
               tk_beaten（1着以外で、勝った艇の決まり手が差し・まくり・まくり差し）
  隣の艇との組み合わせ: nb_in_beaten, nb_out_att, race_c1_nige, race_c1_miss, race_att_max234, own_att_x_c1miss
  場×コース: vt_nige（1コース）, vt_makuri・vt_sashi・vt_mz（2〜6コース）
k は実験で学習期間（2023-12-16〜2025-12-14）の行だけから決めた値（models/experiments/technique/k.json）を固定で持つ。
"""
import sqlite3
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import style_form as SF

TK = ["tk_nige", "tk_miss", "tk_makuri", "tk_sashi", "tk_mz", "tk_beaten"]
VT = ["vt_nige", "vt_makuri", "vt_sashi", "vt_mz"]
NB = ["nb_in_beaten", "nb_out_att", "race_c1_nige", "race_c1_miss", "race_att_max234", "own_att_x_c1miss"]
TECH_FEATURES = ["tk_n"] + TK + ["tk_att"] + NB + VT

# 引き寄せの強さ（実験で学習期間の行だけから選んだ値。models/experiments/technique/k.json）
K = {"tk_nige": 10, "tk_miss": 10, "tk_makuri": 40, "tk_sashi": 160, "tk_mz": 80, "tk_beaten": 40,
     "vt_nige": 160, "vt_makuri": 320, "vt_sashi": 320, "vt_mz": 320}

VALS = ["started", "win", "w_nige", "w_makuri", "w_sashi", "w_mz", "beaten", "miss"]
NUM = {"tk_nige": "w_nige", "tk_miss": "miss", "tk_makuri": "w_makuri", "tk_sashi": "w_sashi", "tk_mz": "w_mz",
       "tk_beaten": "beaten", "vt_nige": "w_nige", "vt_makuri": "w_makuri", "vt_sashi": "w_sashi", "vt_mz": "w_mz"}
ONLY_C1 = {"tk_nige", "tk_miss", "vt_nige"}
ONLY_C26 = {"tk_makuri", "tk_sashi", "tk_mz", "vt_makuri", "vt_sashi", "vt_mz"}


def load_history(con: sqlite3.Connection, end: str, start: str | None = None) -> pd.DataFrame:
    """start〜end の成立レースの全走（本番の進入が分かるもの）と数え方の印。
    start を省くと最初から。窓は365日なので、予測する最初の日の366日前からあれば足りる。"""
    lo = start or "0000-00-00"
    h = pd.read_sql_query(
        "SELECT r.race_date, r.venue_code, r.res_technique, e.toban, e.res_rank, e.res_rank_text, e.res_course "
        "FROM entries e JOIN races r USING(race_id) "
        "WHERE r.res_status = '成立' AND r.race_date BETWEEN ? AND ? AND e.res_course IS NOT NULL",
        con, params=(lo, end))
    txt = h["res_rank_text"].fillna("").str.strip()
    h["date"] = pd.to_datetime(h["race_date"])
    h["started"] = (h["res_rank"].notna() | txt.str[0].isin(["F", "L", "S"])).astype(int)
    h["win"] = (h["res_rank"] == 1).astype(int)
    tech = h["res_technique"].map(SF.TECH)
    for t in ("nige", "sashi", "makuri", "mz"):
        h[f"w_{t}"] = (h["win"].astype(bool) & (tech == t)).astype(int)
    h["beaten"] = (h["started"].astype(bool) & (h["win"] == 0) & tech.isin(["sashi", "makuri", "mz"])).astype(int)
    h["miss"] = (h["started"].astype(bool) & (h["win"] == 0)).astype(int)
    h["course"] = h["res_course"].astype(int)
    h["venue_code"] = h["venue_code"].astype(int)
    return h


def counts(q: pd.DataFrame, h: pd.DataFrame) -> pd.DataFrame:
    """q（race_date, venue_code, toban, course）の各行の、窓 [D−365, D−1] の回数（選手×コース・全体×コース・場×コース）。
    登録番号が空の行は、選手×コースの回数が 0 になる。"""
    q = q[["race_date", "venue_code", "toban", "course"]].copy().reset_index(drop=True)
    for c in ("venue_code", "toban", "course"):
        q[c] = pd.to_numeric(q[c], errors="coerce")
    q["race_dt"] = pd.to_datetime(q["race_date"])
    q["s365"] = q["race_dt"] - pd.Timedelta(days=SF.WIN_DAYS)
    out = {}
    for pre, keys in (("n", ["toban", "course"]), ("p", ["course"]), ("v", ["venue_code", "course"])):
        w = SF.window(h, q, keys, VALS)
        for c in VALS:
            out[f"{pre}_{c}"] = w[c].to_numpy()
    return pd.DataFrame(out)


def rates(cn: pd.DataFrame, course: np.ndarray, k: dict) -> pd.DataFrame:
    """回数と k から、引き寄せた率（TK・VT）と tk_n・tk_att を作る。当てはまらないコースの行は空。"""
    r = pd.DataFrame(index=cn.index)
    r["tk_n"] = cn["n_started"].to_numpy()
    with np.errstate(all="ignore"):
        for name in TK + VT:
            col = NUM[name]
            prior = cn[f"p_{col}"] / cn["p_started"].replace(0, np.nan)
            src = "n" if name.startswith("tk_") else "v"
            v = SF.shrink(cn[f"{src}_{col}"], cn[f"{src}_started"], prior, k[name])
            v = np.where(np.isnan(prior), np.nan, v)
            if name in ONLY_C1:
                v = np.where(course == 1, v, np.nan)
            elif name in ONLY_C26:
                v = np.where(course >= 2, v, np.nan)
            r[name] = v
    r["tk_att"] = r["tk_makuri"] + r["tk_sashi"] + r["tk_mz"]
    return r


def relations(course: np.ndarray, r: pd.DataFrame) -> pd.DataFrame:
    """6行ずつ1レース（艇番順）。course と率 r から NB の列を作る（同じコースが2艇なら艇番の若い方）。"""
    n = len(course) // 6
    c = course.reshape(n, 6).astype(int)
    rows = np.arange(n)
    col = lambda x: np.asarray(x, dtype=float).reshape(n, 6)  # noqa: E731
    vals = {"beaten": col(r["tk_beaten"]), "out": col(r["tk_makuri"]) + col(r["tk_mz"]), "att": col(r["tk_att"]),
            "nige": col(r["tk_nige"]), "miss": col(r["tk_miss"])}
    by_c = {}
    for name, v in vals.items():
        m = np.full((n, 8), np.nan)          # 0〜7（0 と 7 は番兵）
        for b in range(5, -1, -1):
            m[rows, c[:, b]] = v[:, b]
        by_c[name] = m
    o = {"nb_in_beaten": by_c["beaten"][rows[:, None], c - 1],
         "nb_out_att": by_c["out"][rows[:, None], c + 1]}
    c1n, c1m = by_c["nige"][:, 1], by_c["miss"][:, 1]
    a234 = by_c["att"][:, 2:5]
    with np.errstate(all="ignore"):
        mx = np.where(np.isnan(a234).all(1), np.nan, np.nanmax(np.where(np.isnan(a234), -1, a234), 1))
    o["race_c1_nige"] = np.repeat(c1n[:, None], 6, 1)
    o["race_c1_miss"] = np.repeat(c1m[:, None], 6, 1)
    o["race_att_max234"] = np.repeat(mx[:, None], 6, 1)
    o["own_att_x_c1miss"] = vals["att"] * o["race_c1_miss"]
    return pd.DataFrame({k: v.reshape(-1) for k, v in o.items()})[NB]


def add_technique(df: pd.DataFrame, h: pd.DataFrame, k: dict = K) -> pd.DataFrame:
    """df（6行ずつ1レース、艇番順。race_date, venue_code, toban, course）に TECH_FEATURES を足す。"""
    assert len(df) % 6 == 0
    cn = counts(df, h)
    course = df["course"].to_numpy(int)
    r = rates(cn, course, k)
    rel = relations(course, r)
    out = df.drop(columns=[c for c in TECH_FEATURES if c in df]).copy()
    for c in ["tk_n"] + TK + ["tk_att"] + VT:
        out[c] = r[c].to_numpy()
    for c in NB:
        out[c] = rel[c].to_numpy()
    return out


def add_to_build(con: sqlite3.Connection, df: pd.DataFrame) -> pd.DataFrame:
    """features.build の結果に TECH_FEATURES を足す（行の順序は保つ）。
    1〜6号艇がそろったレースだけ計算し、そろわないレース（欠場など）の行は空にする。"""
    if df.empty:
        return df.assign(**{c: np.nan for c in TECH_FEATURES})
    full = df.groupby("race_id")["boat_no"].transform(lambda s: len(s) == 6 and sorted(s) == [1, 2, 3, 4, 5, 6])
    sub = df[full.to_numpy()].sort_values(["race_id", "boat_no"])
    out = df.drop(columns=[c for c in TECH_FEATURES if c in df]).copy()
    for c in TECH_FEATURES:
        out[c] = np.nan
    if sub.empty:
        return out
    lo = (date.fromisoformat(df["race_date"].min()) - timedelta(days=SF.WIN_DAYS + 1)).isoformat()
    h = load_history(con, df["race_date"].max(), start=lo)
    t = add_technique(sub.reset_index(), h)        # "index" 列に元の行の位置が残る
    out.loc[t["index"].to_numpy(), TECH_FEATURES] = t[TECH_FEATURES].to_numpy()
    return out
