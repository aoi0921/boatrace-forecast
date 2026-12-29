"""実験用（2026-12-21）：決まり手を中間の目標にした多段モデル（案B。docs/design_multistage_simulation.md 3章③④⑤）。

本番の予測（predict.py・sitegen.py）からは呼ばない。台本 scripts/experiment_multistage*.py だけが使う。

③ 1着艇×決まり手の同時モデル
   1レース＝(艇×決まり手) の行の集まり。決まり手は 逃げ／差し／まくり／まくり差し／その他（抜き・恵まれ）の5つ。
   1コース（展示の進入。無ければ艇番）の艇は {逃げ, その他}、2〜6コースの艇は {差し, まくり, まくり差し, その他}
   の行だけを作り、その行の集まりの中のソフトマックス（stage.py と同じ考え方の独自の目的関数。行の数がレースで変わる）。
④ 2着モデル：stage2 に、1着の艇の決まり手（カテゴリ）と、決まり手×位置の過去の率を足す。
⑤ 3着モデル：stage3 に同様に足す。
3連単 P(i,j,k) = Σ_t P(1着=i, 決まり手=t) × P(j|i,t) × P(k|i,j,t)

データリーク対策：
- 過去の集計（選手×コース×決まり手、場×コース×決まり手、決まり手×位置）は、窓 [D−365, D−1] の成立レースだけ。
  当日の他のレース・そのレース自身の結果は使わない（style_form.window と、日ごとの累積の差 _Cum.window）。
- 数える側（過去のレース）は本番の進入 res_course、引く側（このレース）は展示の進入 course（technique.py と同じ）。
- そのレースの着順・決まり手は、学習のラベルと、学習時の条件（④⑤の「実際の1着・決まり手」）にだけ使う。
  予測では、全ての (1着, 決まり手) と (1着, 決まり手, 2着) について計算し、③の確率で重み付けして足す。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb

from . import combos, stage, style_form as SF

TECHS = ("nige", "sashi", "makuri", "mz", "other")
TECH_JA = ("逃げ", "差し", "まくり", "まくり差し", "その他")
NT = len(TECHS)
TECH_CODE = {"逃げ": 0, "差し": 1, "まくり": 2, "まくり差し": 3, "抜き": 4, "恵まれ": 4}
# ALLOWED[コース, 決まり手]（コース 0〜7。0 と 7 は番兵）
ALLOWED = np.zeros((8, NT), bool)
ALLOWED[1, [0, 4]] = True
ALLOWED[2:7, 1:5] = True

PVALS = ["started"] + [f"w{t}" for t in range(NT)] + [f"l{t}" for t in range(NT)]
COUNT_COLS = [f"{p}_{v}" for p in ("n", "p", "v") for v in PVALS]   # 選手×コース・全体×コース・場×コース
JOINT_COLS = ["ms_tech", "ms_own", "ms_ven", "ms_nat", "ms_in_lost", "ms_c1_lost", "ms_own_rel"]
COND_EXTRA = {2: ["w_tech", "pos2_nat", "pos2_ven"], 3: ["w_tech", "pos3_nat", "pos3_ven"]}
K_GRID = [2, 5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120, 10240]
WIN_DAYS = SF.WIN_DAYS

_PI = np.array([p[0] for p in combos.PERMS])
_PJ = np.array([p[1] for p in combos.PERMS])
_PK = np.array([p[2] for p in combos.PERMS])


# ---------------------------------------------------------------- 履歴（過去の集計の材料）
def load_history(con, start: str, end: str) -> pd.DataFrame:
    """start〜end の成立レースの全走。数え方は technique.load_history と同じ（出走＝着順あり か F・L・S）。"""
    h = pd.read_sql_query(
        "SELECT r.race_date, r.race_id, r.venue_code, r.res_technique, e.toban, e.res_rank, e.res_rank_text, "
        "e.res_course FROM entries e JOIN races r USING(race_id) "
        "WHERE r.res_status = '成立' AND r.race_date BETWEEN ? AND ?", con, params=(start, end))
    txt = h["res_rank_text"].fillna("").str.strip()
    h["date"] = pd.to_datetime(h["race_date"])
    h["started"] = (h["res_rank"].notna() | txt.str[0].isin(["F", "L", "S"])).astype(int)
    h["win"] = (h["res_rank"] == 1).astype(int)
    h["t"] = h["res_technique"].map(TECH_CODE)
    for t in range(NT):
        h[f"w{t}"] = (h["win"].astype(bool) & (h["t"] == t)).astype(int)
        h[f"l{t}"] = (h["started"].astype(bool) & (h["win"] == 0) & (h["t"] == t)).astype(int)
    h["venue_code"] = h["venue_code"].astype(int)
    return h


def player_counts(q: pd.DataFrame, h: pd.DataFrame) -> pd.DataFrame:
    """q（race_date, venue_code, toban, course。course は展示の進入）の各行の窓 [D−365, D−1] の回数。"""
    q = q[["race_date", "venue_code", "toban", "course"]].copy().reset_index(drop=True)
    for c in ("venue_code", "toban", "course"):
        q[c] = pd.to_numeric(q[c].astype(str), errors="coerce")
    q["race_dt"] = pd.to_datetime(q["race_date"])
    q["s365"] = q["race_dt"] - pd.Timedelta(days=WIN_DAYS)
    hc = h.dropna(subset=["res_course"]).copy()
    hc["course"] = hc["res_course"].astype(int)
    out = {}
    for pre, keys in (("n", ["toban", "course"]), ("p", ["course"]), ("v", ["venue_code", "course"])):
        w = SF.window(hc, q, keys, PVALS)
        for c in PVALS:
            out[f"{pre}_{c}"] = w[c].to_numpy(np.float32)
    return pd.DataFrame(out)


def _shrink(num, den, prior, k):
    with np.errstate(all="ignore"):
        v = (num + np.nan_to_num(prior) * k) / (den + k)
    return np.where(np.isnan(prior), np.nan, v)


def player_rates(cn: pd.DataFrame, k: dict) -> dict[str, np.ndarray]:
    """回数から (行数, 5) の率：own（選手×コース×決まり手で1着）、ven（場×コース）、nat（全体×コース）、
    lost（選手×コースで、1着以外かつ勝った艇の決まり手が t）。k = {"own": [5], "ven": [5], "lost": [5]}。"""
    out = {n: np.full((len(cn), NT), np.nan) for n in ("own", "ven", "nat", "lost")}
    with np.errstate(all="ignore"):
        ps = cn["p_started"].to_numpy(float)
        ps = np.where(ps > 0, ps, np.nan)
        for t in range(NT):
            prior_w = cn[f"p_w{t}"].to_numpy(float) / ps
            prior_l = cn[f"p_l{t}"].to_numpy(float) / ps
            out["nat"][:, t] = prior_w
            out["own"][:, t] = _shrink(cn[f"n_w{t}"].to_numpy(float), cn["n_started"].to_numpy(float), prior_w, k["own"][t])
            out["ven"][:, t] = _shrink(cn[f"v_w{t}"].to_numpy(float), cn["v_started"].to_numpy(float), prior_w, k["ven"][t])
            out["lost"][:, t] = _shrink(cn[f"n_l{t}"].to_numpy(float), cn["n_started"].to_numpy(float), prior_l, k["lost"][t])
    return out


# ---------------------------------------------------------------- 決まり手×位置の過去の率（日ごとの累積）
class _Cum:
    """C[m] = 日の番号 m より前（m は含まない）の合計。窓 [D−365, D−1] = C[iD] − C[iD−365]。"""

    def __init__(self, day_idx: np.ndarray, key: np.ndarray, val: np.ndarray, ndays: int, nkeys: int):
        a = np.zeros((ndays + 1, nkeys), np.float32)
        np.add.at(a, (day_idx + 1, key), val)      # 日 d の値は C[d+1] 以降に入る
        self.C = np.cumsum(a, axis=0, dtype=np.float32)
        self.ndays = ndays

    def window(self, di: np.ndarray, key: np.ndarray) -> np.ndarray:
        hi = np.clip(di, 0, self.ndays)
        lo = np.clip(di - WIN_DAYS, 0, self.ndays)
        return self.C[hi, key] - self.C[lo, key]


class PosTable:
    """勝った艇の本番のコース cw・決まり手 t に対する、ほかの艇のコース c の2着率・3着率（過去の結果から数える）。
      pos2: 全国 (cw,t,c)、場 (v,cw,t,c)
      pos3: 全国 (cw,t,c2,c)（c2＝2着の艇のコース）、全国 (cw,t,c)、場 (v,cw,t,c)
    数える対象は、1着の艇・決まり手・本番の進入がそろうレースの、出走した（1着以外の）艇。"""

    def __init__(self, h: pd.DataFrame):
        self.base = h["date"].min().normalize()
        g = h.copy()
        g["c"] = g["res_course"]
        rk = g["res_rank"]
        first = g[rk == 1].drop_duplicates("race_id", keep=False).set_index("race_id")["c"]
        second = g[rk == 2].drop_duplicates("race_id", keep=False).set_index("race_id")["c"]
        g["cw"] = g["race_id"].map(first)
        g["c2"] = g["race_id"].map(second)
        g = g[(g["started"] == 1) & (g["win"] == 0) & g["c"].notna() & g["cw"].notna() & g["t"].notna()]
        di = (g["date"] - self.base).dt.days.to_numpy()
        self.ndays = int(di.max()) + 1
        cw, t, c = (g["cw"].to_numpy(int) - 1), g["t"].to_numpy(int), (g["c"].to_numpy(int) - 1)
        v = g["venue_code"].to_numpy(int) - 1
        is2 = (g["res_rank"] == 2).to_numpy(np.float32)
        is3 = (g["res_rank"] == 3).to_numpy(np.float32)
        one = np.ones(len(g), np.float32)
        k2 = self.key2(cw, t, c)
        nd = self.ndays
        self.p2 = (_Cum(di, k2, is2, nd, 180), _Cum(di, k2, one, nd, 180))
        self.p2v = (_Cum(di, v * 180 + k2, is2, nd, 24 * 180), _Cum(di, v * 180 + k2, one, nd, 24 * 180))
        m3 = (g["res_rank"] != 2).to_numpy() & g["c2"].notna().to_numpy()   # 2着の艇を除き、2着のコースが分かる
        c2 = np.nan_to_num(g["c2"].to_numpy(float), nan=1).astype(int) - 1
        k3 = self.key3(cw, t, c2, c)
        self.p3 = (_Cum(di[m3], k3[m3], is3[m3], nd, 1080), _Cum(di[m3], k3[m3], one[m3], nd, 1080))
        self.p3m = (_Cum(di[m3], k2[m3], is3[m3], nd, 180), _Cum(di[m3], k2[m3], one[m3], nd, 180))
        kv = v[m3] * 180 + k2[m3]
        self.p3v = (_Cum(di[m3], kv, is3[m3], nd, 24 * 180), _Cum(di[m3], kv, one[m3], nd, 24 * 180))

    @staticmethod
    def key2(cw, t, c):
        return (np.asarray(cw) * NT + np.asarray(t)) * 6 + np.asarray(c)

    @staticmethod
    def key3(cw, t, c2, c):
        return ((np.asarray(cw) * NT + np.asarray(t)) * 6 + np.asarray(c2)) * 6 + np.asarray(c)

    def day_index(self, dates) -> np.ndarray:
        return (pd.to_datetime(pd.Series(dates)) - self.base).dt.days.to_numpy()

    @staticmethod
    def _rate(pair, di, key):
        num, den = pair[0].window(di, key), pair[1].window(di, key)
        with np.errstate(all="ignore"):
            return num, den, np.where(den > 0, num / den, np.nan)

    def pos2(self, di, v, cw, t, c, k):
        """コースは1〜6、v は場コード1〜24。戻り値 (全国の率, 場の率（全国へ k で引き寄せ）)。"""
        key = self.key2(cw - 1, t, c - 1)
        _, _, nat = self._rate(self.p2, di, key)
        vn, vd, _ = self._rate(self.p2v, di, (v - 1) * 180 + key)
        return nat, _shrink(vn, vd, nat, k)

    def pos3(self, di, v, cw, t, c2, c, k):
        key = self.key2(cw - 1, t, c - 1)
        _, _, nat4 = self._rate(self.p3, di, self.key3(cw - 1, t, c2 - 1, c - 1))
        _, _, nat3 = self._rate(self.p3m, di, key)
        vn, vd, _ = self._rate(self.p3v, di, (v - 1) * 180 + key)
        return nat4, _shrink(vn, vd, nat3, k)


# ---------------------------------------------------------------- レースの配列
class Races:
    """6行ずつ1レース（艇番順）の表から、多段モデルに要る配列をまとめる。
    X: 特徴量 (行数, F) float32（カテゴリは番号）、W: stage.W_COLS (行数, 5)。
    rates: player_rates の結果（(行数,5) が4つ）。pos: PosTable。"""

    def __init__(self, df: pd.DataFrame, feats: list[str], cats: list[str], rates: dict, pos: PosTable):
        n = len(df) // 6
        self.n, self.feats, self.cats = n, list(feats), [c for c in cats if c in feats]
        X = np.empty((len(df), len(feats)), np.float32)
        for j, c in enumerate(feats):
            s = df[c]
            if isinstance(s.dtype, pd.CategoricalDtype):
                v = s.cat.codes.to_numpy().astype(np.float32)
                v[v < 0] = np.nan
            else:
                v = s.to_numpy(np.float32)
            X[:, j] = v
        self.X = X
        self.W = np.stack([df[c].to_numpy(np.float32) for c in stage.W_COLS], 1)
        self.course = df["course"].to_numpy(int).reshape(n, 6)
        self.venue = pd.to_numeric(df["venue_code"].astype(str), errors="coerce").to_numpy(int).reshape(n, 6)[:, 0]
        self.di = pos.day_index(df["race_date"].to_numpy().reshape(n, 6)[:, 0])
        self.rates = {k: v.reshape(n, 6, NT).astype(np.float32) for k, v in rates.items()}
        self.pos = pos

    def subset(self, races: np.ndarray) -> "Races":
        o = object.__new__(Races)
        rows = (races[:, None] * 6 + np.arange(6)).ravel()
        o.n, o.feats, o.cats, o.pos = len(races), self.feats, self.cats, self.pos
        o.X, o.W = self.X[rows], self.W[rows]
        o.course, o.venue, o.di = self.course[races], self.venue[races], self.di[races]
        o.rates = {k: v[races] for k, v in self.rates.items()}
        return o

    def allowed(self) -> np.ndarray:
        """(n,6,5) その艇×決まり手の行を作るか。"""
        return ALLOWED[np.clip(self.course, 0, 7)]

    def by_course(self, v: np.ndarray) -> np.ndarray:
        """v (n,6,…) → (n,8,…)：コースごとの値（同じコースが2艇なら艇番の若い方。0・7 は番兵で空）。"""
        out = np.full((self.n, 8) + v.shape[2:], np.nan, np.float32)
        r = np.arange(self.n)
        for b in range(5, -1, -1):
            out[r, self.course[:, b]] = v[:, b]
        return out


# ---------------------------------------------------------------- ③ 1着×決まり手
def joint_names(feats):
    return list(feats) + JOINT_COLS


def joint_matrix(R: Races):
    """全レースの (艇×決まり手) の行。戻り値 (M, r, b, t, sizes)。行は レース→艇→決まり手 の順。"""
    ok = R.allowed()
    r, b, t = np.nonzero(ok)
    sizes = ok.reshape(R.n, -1).sum(1)
    rt = R.rates
    own, ven, nat = rt["own"][r, b, t], rt["ven"][r, b, t], rt["nat"][r, b, t]
    lost_c = R.by_course(rt["lost"])                  # (n,8,5)
    c = R.course[r, b]
    in_lost = lost_c[r, np.clip(c - 1, 0, 7), t]
    c1_lost = np.where(c == 1, np.nan, lost_c[r, 1, t])
    with np.errstate(all="ignore"):
        rel = own / nat
    extra = np.stack([t.astype(np.float32), own, ven, nat, in_lost, c1_lost, rel], 1).astype(np.float32)
    M = np.concatenate([R.X[r * 6 + b], extra], 1)
    return M, r, b, t, sizes


def seg_softmax(s: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    mx = np.maximum.reduceat(s, starts)
    e = np.exp(s - np.repeat(mx, sizes))
    return e / np.repeat(np.add.reduceat(e, starts), sizes)


def seg_obj(sizes: np.ndarray):
    def f(preds, ds):
        y = ds.get_label()
        p = seg_softmax(preds, sizes)
        return p - y, np.maximum(p * (1 - p), 1e-6)
    return f


def seg_eval(sizes: np.ndarray):
    def f(preds, ds):
        y = ds.get_label()
        p = seg_softmax(preds, sizes)
        return "joint_nll", float(-np.log(np.clip(p[y > 0], 1e-12, None)).mean()), False
    return f


def labels(df: pd.DataFrame, tech_raw: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """レースごとの (1着の艇 0〜5, 決まり手 0〜4, 着順 (n,3) の艇番1〜6)。分からないところは −1 / 0。
    決まり手は、1着の艇の展示の進入で作れない組（例：展示2コースの艇の逃げ）なら「その他」に入れる。"""
    n = len(df) // 6
    rank = np.nan_to_num(df["res_rank"].to_numpy(float), nan=0).reshape(n, 6)
    course = df["course"].to_numpy(int).reshape(n, 6)
    order = np.zeros((n, 3), int)
    for k in (1, 2, 3):
        one = (rank == k).sum(1) == 1
        order[one, k - 1] = (rank[one] == k).argmax(1) + 1
    win = order[:, 0] - 1
    t = tech_raw.map(TECH_CODE).to_numpy(float).reshape(n, 6)[:, 0]
    t = np.where(np.isnan(t), -1, t).astype(int)
    ok = (win >= 0) & (t >= 0)
    cw = np.where(win >= 0, course[np.arange(n), np.maximum(win, 0)], 0)
    bad = ok & ~ALLOWED[np.clip(cw, 0, 7), np.maximum(t, 0)]
    t2 = np.where(bad, 4, t)
    t2[~ok] = -1
    info = {"races": int(n), "no_winner": int((win < 0).sum()), "no_tech": int(((win >= 0) & (t < 0)).sum()),
            "remapped_to_other": int(bad.sum())}
    return np.where(ok, win, -1), t2, order, info


def joint_label(r, b, t, win, tech):
    return ((b == win[r]) & (t == tech[r])).astype(np.float32)


def predict_joint(model, R: Races, chunk: int = 8000, threads: int | None = None) -> np.ndarray:
    """(n,6,5) の P(1着=i, 決まり手=t)。作らない組は0。"""
    out = np.zeros((R.n, 6, NT), np.float32)
    kw = {} if threads is None else {"num_threads": threads}
    for s in range(0, R.n, chunk):
        sub = R.subset(np.arange(s, min(s + chunk, R.n)))
        M, r, b, t, sizes = joint_matrix(sub)
        p = seg_softmax(model.predict(M, **kw), sizes)
        out[s + r, b, t] = p
    return out


# ---------------------------------------------------------------- ④⑤ 決まり手を条件にした2着・3着
def cond_names(feats, st: int):
    return list(feats) + stage.cond_cols(st) + COND_EXTRA[st]


def cond_matrix(R: Races, rr, cand, given: list, tech, k: float, st: int) -> np.ndarray:
    """候補の艇の行（レース rr、艇の位置 cand）に、先に入った艇（given＝[1着] か [1着, 2着]）の情報と、
    1着の決まり手 tech、決まり手×位置の過去の率を足す（stage.cond_frame と同じ列の並び＋COND_EXTRA）。"""
    own_c = R.course[rr, cand]
    parts = [R.X[rr * 6 + cand]]
    for g in given:
        w = R.W[rr * 6 + g]
        parts += [w, (own_c - w[:, 0]).astype(np.float32)[:, None]]
    cw = R.course[rr, given[0]]
    if st == 2:
        nat, ven = R.pos.pos2(R.di[rr], R.venue[rr], cw, tech, own_c, k)
    else:
        nat, ven = R.pos.pos3(R.di[rr], R.venue[rr], cw, tech, R.course[rr, given[1]], own_c, k)
    parts.append(np.stack([np.asarray(tech, np.float32) * np.ones(len(rr), np.float32), nat, ven], 1).astype(np.float32))
    return np.concatenate(parts, 1)


def cond_train(R: Races, win, tech, order, st: int, k: float):
    """学習用：実際の1着（と2着）・決まり手を条件に、残りの艇の中で st 着かどうか。"""
    need = order[:, :st].min(1) > 0
    ok = need & (tech >= 0)
    r = np.flatnonzero(ok)
    given = [order[r, m] - 1 for m in range(st - 1)]
    g = 7 - st
    taken = np.zeros((len(r), 6), bool)
    for gv in given:
        taken[np.arange(len(r)), gv] = True
    cand = np.argsort(taken, axis=1, kind="stable")[:, :g]
    rr = np.repeat(r, g)
    M = cond_matrix(R, rr, cand.ravel(), [np.repeat(gv, g) for gv in given], np.repeat(tech[r], g), k, st)
    y = ((order[rr, st - 1] - 1) == cand.ravel()).astype(np.float32)
    return M, y


def predict_cond(model, R: Races, st: int, k: float, mask_joint: np.ndarray | None = None,
                 threads: int | None = None, min_p: float = 0.0, pj: np.ndarray | None = None) -> np.ndarray:
    """st=2 → (n,6,6,5) の P(j | i, t)、st=3 → (n,6,6,6,5) の P(k | i, j, t)。
    作らない (i,t) の組（その艇の展示コースでありえない決まり手）は計算しない（0のまま）。
    min_p>0 と pj を渡すと、P(i,t) が min_p 未満の組も省く（省いた分は3連単で0になる）。"""
    kw = {} if threads is None else {"num_threads": threads}
    shape = (R.n, 6, 6, NT) if st == 2 else (R.n, 6, 6, 6, NT)
    out = np.zeros(shape, np.float32)
    ok = R.allowed()
    if pj is not None and min_p > 0:
        ok = ok & (pj >= min_p)
    g = 7 - st
    for i in range(6):
        for t in range(NT):
            races = np.flatnonzero(ok[:, i, t])
            if not len(races):
                continue
            js = [None] if st == 2 else [j for j in range(6) if j != i]
            for j in js:
                od = [i] if st == 2 else [i, j]
                cand = np.array([b for b in range(6) if b not in od])
                rr = np.repeat(races, g)
                M = cond_matrix(R, rr, np.tile(cand, len(races)), [np.full(len(rr), b) for b in od],
                                np.full(len(rr), t), k, st)
                p = stage.softmax(model.predict(M, **kw).reshape(len(races), g))
                if st == 2:
                    out[races[:, None], i, cand[None, :], t] = p
                else:
                    out[races[:, None], i, j, cand[None, :], t] = p
    return out


def trifecta(pj: np.ndarray, p2: np.ndarray, p3: np.ndarray, chunk: int = 5000) -> np.ndarray:
    """pj (n,6,5)、p2 (n,6,6,5)、p3 (n,6,6,6,5) → 3連単 (n,120)（combos.PERMS の順、合計1）。"""
    out = np.zeros((len(pj), len(combos.PERMS)))
    for s in range(0, len(pj), chunk):
        e = slice(s, s + chunk)
        t = (pj[e][:, _PI, :] * p2[e][:, _PI, _PJ, :] * p3[e][:, _PI, _PJ, _PK, :]).sum(-1).astype(float)
        out[e] = t / np.clip(t.sum(1, keepdims=True), 1e-300, None)
    return out


# ---------------------------------------------------------------- 学習の共通
def fit_np(M, y, names, cats, params, obj, feval=None, Mv=None, yv=None, rounds: int = 3000):
    p = dict(params, objective=obj, metric="None")
    cat_idx = [names.index(c) for c in cats if c in names]
    dtr = lgb.Dataset(M, y, feature_name=names, categorical_feature=cat_idx, free_raw_data=True)
    if Mv is None:
        return lgb.train(p, dtr, num_boost_round=rounds)
    dva = lgb.Dataset(Mv, yv, reference=dtr, free_raw_data=True)
    return lgb.train(p, dtr, num_boost_round=rounds, valid_sets=[dva], feval=feval,
                     callbacks=[lgb.early_stopping(100, verbose=False)])
