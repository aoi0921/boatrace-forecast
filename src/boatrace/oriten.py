"""実験用（2026-12-26）：オリジナル展示データ（一周・まわり足・直線）の特徴量。

本番の予測（predict.py・sitegen.py）からは呼ばない。台本 scripts/experiment_oriten*.py だけが使う。
測る区間が場ごとに違うので、秒数そのものは特徴量にしない。レースの6艇の中での差と順位だけを使う。

ot_{lap,turn,str}_z    … (自分のタイム − レース平均) ÷ その場の「ふだんのばらつき」。負＝速い
ot_{lap,turn,str}_rank … レース内の順位（1＝最速。同じタイムは同じ順位）
ot_mean_z / ot_mean_rank … 3項目の z の平均と、その順位
「ふだんのばらつき」＝その場の、レース日より前の日の全レースの「レース内の平均絶対偏差」の平均（MIN_PAST レース未満なら欠け）。
極端な外れは、レースの中央値から CLIP×ばらつき までに丸めてから平均を取る。

データリーク対策：使う値はそのレースの展示タイムと、前日までの展示タイムだけ。着順・払戻は読まない。
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

ITEMS = ("lap", "turn", "str")
HEAD = {"一周": "lap", "まわり足": "turn", "直線": "str"}
OT_FEATURES = [f"ot_{k}_{s}" for k in ITEMS for s in ("z", "rank")] + ["ot_mean_z", "ot_mean_rank"]
VENUES = (4, 7, 15, 24)
MIN_PAST = 30
CLIP = 6.0


def parse_body(body: str) -> dict[int, dict[str, float]]:
    """1レース分の本文 → {艇番: {lap, turn, str}}。見出しの並びは本文の3行目から読む。「--.--」「欠場」は NaN。"""
    lines = body.splitlines()
    if len(lines) < 4:
        return {}
    cols = [HEAD["".join(h.split())] for h in lines[2].split("\t")]
    out = {}
    for ln in lines[3:]:
        p = ln.split("\t")
        if len(p) != 2 + len(cols):
            continue
        out[int(p[0])] = {k: _num(v) for k, v in zip(cols, p[2:])}
    return out


def _num(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return float("nan")


def load_raw(db_path, end: str = "9999-12-31") -> tuple[pd.DataFrame, np.ndarray]:
    """戻り値：キーの表（venue, race_date, race_no。日付順）と (レース数, 6艇, 3項目) のタイム。"""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    q = con.execute("SELECT venue, race_date, race_no, body FROM queue WHERE status='ok' AND race_date <= ? "
                    "ORDER BY race_date, venue, race_no", (end,)).fetchall()
    con.close()
    keys, vals = [], []
    for v, d, r, body in q:
        rec = parse_body(body)
        if not rec:
            continue
        a = np.full((6, 3), np.nan)
        for b, x in rec.items():
            a[b - 1] = [x.get(k, np.nan) for k in ITEMS]
        keys.append((v, d, r))
        vals.append(a)
    return pd.DataFrame(keys, columns=["venue", "race_date", "race_no"]), np.array(vals)


def _nanmean(a, axis):
    n = (~np.isnan(a)).sum(axis, keepdims=True)
    return np.where(n > 0, np.nansum(a, axis, keepdims=True) / np.maximum(n, 1), np.nan)


def _rank(a: np.ndarray) -> np.ndarray:
    """(n,6) のレース内順位（小さいほど1位、同じ値は同じ順位、欠けは欠け）。"""
    r = (a[:, None, :] < a[:, :, None]).sum(2) + 1.0
    return np.where(np.isnan(a), np.nan, r)


def past_scale(keys: pd.DataFrame, vals: np.ndarray) -> np.ndarray:
    """(n,3)：同じ場の、レース日より前の日のレースの、レース内の平均絶対偏差（中央値から）の平均。"""
    with np.errstate(all="ignore"):
        med = _nanmedian(vals)
        mad = _nanmean(np.abs(vals - med), 1)[:, 0, :]
    out = np.full((len(keys), 3), np.nan)
    ven, day = keys["venue"].to_numpy(), keys["race_date"].to_numpy()
    for v in np.unique(ven):
        ix = np.flatnonzero(ven == v)
        days, inv = np.unique(day[ix], return_inverse=True)
        for k in range(3):
            m = mad[ix, k]
            ok = ~np.isnan(m)
            s = np.bincount(inv, np.where(ok, m, 0), len(days))
            c = np.bincount(inv, ok.astype(float), len(days))
            ps, pc = np.cumsum(s) - s, np.cumsum(c) - c        # その日を含まない
            sc = np.where(pc >= MIN_PAST, ps / np.maximum(pc, 1), np.nan)
            out[ix, k] = sc[inv]
    return out


def _nanmedian(vals):
    a = np.sort(vals, 1)                                       # NaN は後ろ
    n = (~np.isnan(a)).sum(1, keepdims=True)
    lo = np.take_along_axis(a, np.maximum((n - 1) // 2, 0), 1)
    hi = np.take_along_axis(a, np.minimum(np.maximum(n // 2, 0), 5), 1)
    return np.where(n > 0, (lo + hi) / 2, np.nan)


def features_of(keys: pd.DataFrame, vals: np.ndarray) -> np.ndarray:
    """(n, 6, len(OT_FEATURES)) の特徴量。"""
    sc = past_scale(keys, vals)[:, None, :]
    med = _nanmedian(vals)
    x = np.where(np.isnan(sc), vals, np.clip(vals, med - CLIP * sc, med + CLIP * sc))
    z = (x - _nanmean(x, 1)) / sc
    cols = []
    for k in range(3):
        cols += [z[:, :, k], _rank(vals[:, :, k])]
    mz = _nanmean(z, 2)[:, :, 0]
    cols += [mz, _rank(np.round(mz, 9))]
    return np.stack(cols, 2).astype(np.float32)
