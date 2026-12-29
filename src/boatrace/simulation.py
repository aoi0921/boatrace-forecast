"""実験用（2026-12-22）：展開シミュレーション（案C。docs/design_multistage_simulation.md 7章）。

本番の予測（predict.py・sitegen.py）からは呼ばない。台本 scripts/experiment_sim*.py だけが使う。

流れ：進入は展示の進入で固定 → 本番STを抜き出す → 展開モデル P(1着=i, 決まり手=t | レース前の材料, ST差)
      → ④⑤（案Bの2着・3着モデル。multistage.py）→ 3連単120通り。
乱数で抜き出すのは ST だけ。1着・決まり手・2着・3着は確率のまま掛けて足す（条件付き期待値。ばらつきが小さい）。
④⑤は ST を使わないので、3連単は「展開モデルの確率を ST について平均したもの」と④⑤の積の和に等しい。

ST の抜き出し方（隣どうしの似かたを入れる）：
  過去の1レース（ドナー）の残差（本番ST − 中心 m）を、6艇まとめて、展示のコース順のまま持ってくる。
  "race_e" ：ST = m + e、"race_u"：ST = m + s×(e/s_ドナー)、"race_cz"：ST = m + c + s×((e−c)/s_ドナー)
  "indep"  ：前段階の作り方（レース共通 c と艇ごと z を別々に抜く）。比べるために残す。
  名前の先頭に "adj_" が付く方式は、先に中心 m を「6艇（コース順）の中心の一次式」で直す（係数はドナーと同じ過去の
  レースで推定）。隣の艇の見込みSTにも引っ張られるため、隣との差は m の差の約8割しか開かない（学習期間で確認）。
  ドナーは同じ風速の区分から選ぶ。公式のSTと同じ 0.01 秒単位に丸める（学習で使う実際のSTと同じ形にする）。
並べ方：コースは展示の進入の小さい順に1〜6番目（同じコースが2艇なら艇番順）。重複のないレースでは展示コースそのもの。
乱数はレースID だけで決まる（作り直しても、1日分だけ作っても同じ値になる）。

データリーク対策：本番ST・着順・決まり手は、展開モデルの学習の入力とラベル、過去のレースの残差（対象のレースより
前の期間のもの）にだけ使う。予測の関数 simulate_joint は、そのレースの本番STを受け取らない。
"""
from __future__ import annotations

import zlib

import numpy as np

from . import multistage as MS
from .sim_fasttree import FastTrees

ST_COLS = ["sv_st", "sv_rel", "sv_rank", "sv_d_in", "sv_d_out", "sv_d_c1", "sv_d_inmin", "sv_d_outmin",
           "sv_in_d_in", "sv_c1_rel", "sv_attack"]
SEED = 20261222


# ---------------------------------------------------------------- 並べ替え
def position_order(course: np.ndarray) -> np.ndarray:
    """(n,6) 展示コース → (n,6) コース順に並べたときの艇の位置（0〜5）。"""
    return np.argsort(course, axis=1, kind="stable")


def to_pos(v: np.ndarray, od: np.ndarray) -> np.ndarray:
    return np.take_along_axis(v, od, 1)


# ---------------------------------------------------------------- ドナー（過去のレースの残差）
class Donors:
    """風速の区分ごとに、過去のレースの残差（コース順の6艇）を持つ。st_pos・m_pos・s_pos は (レース,6) のコース順。"""

    def __init__(self, st_pos, m_pos, s_pos, wbin, method: str, min_n: int = 300):
        ok = ~np.isnan(st_pos).any(1) & ~np.isnan(m_pos).any(1)
        self.coef, self.full_method = None, method
        if method.startswith("adj_"):
            method = method.replace("adj_", "race_")
            self.coef = np.linalg.lstsq(np.c_[m_pos[ok], np.ones(ok.sum())], st_pos[ok], rcond=None)[0]     # (7,6)
        e, s, w = (st_pos - self.center(m_pos))[ok], s_pos[ok], np.asarray(wbin)[ok]
        if method == "race_e":
            c, z = np.zeros(len(e)), e
        elif method == "race_u":
            c, z = np.zeros(len(e)), e / s
        elif method == "race_cz":
            c = e.mean(1)
            z = (e - c[:, None]) / s
        else:
            raise ValueError(method)
        self.method, self.n = method, int(ok.sum())
        self.c, self.z = [], []
        for b in range(4):
            m = w == b
            m = m if m.sum() >= min_n else np.ones(len(w), bool)
            self.c.append(c[m].astype(np.float32))
            self.z.append(z[m].astype(np.float32))
        self._leaf: dict = {}

    def center(self, m_pos):
        """STモデルの中心（コース順）→ この方式での中心。"""
        return m_pos if self.coef is None else m_pos @ self.coef[:6] + self.coef[6]

    def leaves(self, b: int, n_leaf: int):
        """残差の似たドナーどうしの n_leaf 個（2のべき乗）の組に、同じ大きさで分ける（層別抽出のため）。
        戻り値 (並べ替えた番号, 組の始まり, 組の大きさ)。分ける向きは、組の中のばらつきが最大の艇。"""
        key = (b, n_leaf)
        if key not in self._leaf:
            x = self.z[b] + self.c[b][:, None]
            groups = [np.arange(len(x))]
            while len(groups) < n_leaf:
                nx = []
                for g in groups:
                    j = int(np.argmax(x[g].var(0)))
                    g = g[np.argsort(x[g, j], kind="stable")]
                    h = len(g) // 2
                    nx += [g[:h], g[h:]]
                groups = nx
            size = np.array([len(g) for g in groups])
            self._leaf[key] = (np.concatenate(groups), np.concatenate([[0], np.cumsum(size)[:-1]]), size)
        return self._leaf[key]


def race_seed(race_id) -> int:
    return SEED ^ zlib.crc32(str(race_id).encode())


def draw_st(race_ids, m_pos, s_pos, wbin, donors: Donors, n_draw: int, stratified: bool = True):
    """(レース, 回数, 6) の本番STの見本（コース順、0.01秒単位）と、回ごとの重み (レース, 回数)。"""
    n = len(race_ids)
    m_pos = donors.center(m_pos)
    ST = np.empty((n, n_draw, 6), np.float32)
    W = np.full((n, n_draw), 1.0 / n_draw)
    for r in range(n):
        rng = np.random.default_rng(race_seed(race_ids[r]))
        b = int(wbin[r])
        u = rng.random(n_draw)
        if stratified:
            idx, start, size = donors.leaves(b, n_draw)
            pick = idx[start + np.minimum((u * size).astype(int), size - 1)]
            W[r] = size / size.sum()
        else:
            pick = np.minimum((u * len(donors.c[b])).astype(int), len(donors.c[b]) - 1)
        z = donors.z[b][pick]
        ST[r] = m_pos[r] + (z if donors.method == "race_e" else donors.c[b][pick, None] + s_pos[r] * z)
    return np.round(ST, 2), W


def draw_st_indep(race_ids, m_pos, s_pos, wbin, pools: dict, n_draw: int, rounding: bool = False):
    """前段階の作り方（c と z を別々に抜く）。比較用。"""
    n = len(race_ids)
    ST = np.empty((n, n_draw, 6), np.float32)
    for r in range(n):
        rng = np.random.default_rng(race_seed(race_ids[r]))
        z, c = pools[int(wbin[r])]
        zz = z[(rng.random((n_draw, 6)) * len(z)).astype(int)]
        ST[r] = m_pos[r] + c[(rng.random(n_draw) * len(c)).astype(int)][:, None] + s_pos[r] * zz
    return np.round(ST, 2) if rounding else ST


# ---------------------------------------------------------------- ST差の特徴量（学習は実際のST、予測はシミュレーションのST）
def st_features(A: np.ndarray) -> np.ndarray:
    """A (M,6) コース順の本番ST（空なし）→ (M,6,len(ST_COLS)) コース順。差は「自分 − 相手」（負＝自分が早い）。"""
    A = np.asarray(A, np.float32)
    M = len(A)
    out = np.full((M, 6, len(ST_COLS)), np.nan, np.float32)
    mean = A.mean(1, keepdims=True)
    out[:, :, 0] = A
    out[:, :, 1] = A - mean
    rk = np.ones((M, 6), np.float32)
    for j in range(6):
        rk += A > A[:, j:j + 1] + 1e-4
    out[:, :, 2] = rk
    d_in = A[:, 1:] - A[:, :-1]
    out[:, 1:, 3] = d_in
    out[:, :-1, 4] = -d_in
    out[:, 1:, 5] = A[:, 1:] - A[:, :1]
    out[:, 1:, 6] = A[:, 1:] - np.minimum.accumulate(A, 1)[:, :-1]
    out[:, :-1, 7] = A[:, :-1] - np.minimum.accumulate(A[:, ::-1], 1)[:, ::-1][:, 1:]
    out[:, 2:, 8] = d_in[:, :-1]
    out[:, :, 9] = A[:, :1] - A[:, 1:].mean(1, keepdims=True)
    out[:, :, 10] = A[:, 1:].min(1, keepdims=True) - A[:, :1]
    return np.round(out, 4)


def dev_names(feats):
    return MS.joint_names(feats) + ST_COLS


def dev_matrix(R: MS.Races, st_pos: np.ndarray, od: np.ndarray):
    """学習用：実際のST（コース順）を足した ③ の行。戻り値は multistage.joint_matrix と同じ形。"""
    M, r, b, t, sizes = MS.joint_matrix(R)
    inv = np.argsort(od, 1)                              # 艇の位置 → コース順の番号
    f = st_features(st_pos)
    return np.concatenate([M, f[r, inv[r, b]]], 1), r, b, t, sizes


# ---------------------------------------------------------------- シミュレーション
def _softmax_rows(s, sizes):
    """s (行, 回数)。レースごと（sizes 行ずつ）のソフトマックス。"""
    st = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    e = np.exp(s - np.repeat(np.maximum.reduceat(s, st, axis=0), sizes, 0))
    return e / np.repeat(np.add.reduceat(e, st, axis=0), sizes, 0)


def joint_given_st(model, R: MS.Races, od, ST: np.ndarray, threads: int | None = None, fast: FastTrees | None = None) -> tuple:
    """ST (n,N,6)（コース順）を入れたときの P(1着, 決まり手 | ST)。戻り値 (行ごと (行,N) の確率, r, b, t)。
    fast（sim_fasttree.FastTrees）を渡すと、LightGBM の代わりに同じ値の速い計算器を使う。"""
    M, r, b, t, sizes = MS.joint_matrix(R)
    n, N = ST.shape[:2]
    inv = np.argsort(od, 1)
    F = st_features(ST.reshape(-1, 6)).reshape(n, N, 6, len(ST_COLS))
    if fast is not None:
        end = np.cumsum(sizes)
        return np.concatenate([_softmax_rows(fast.race(M[e - k:e], b[e - k:e], F[q][:, inv[q]]), np.array([k]))
                               for q, (e, k) in enumerate(zip(end, sizes))]), r, b, t
    big = np.empty((len(M) * N, M.shape[1] + len(ST_COLS)), np.float32)
    big[:, :M.shape[1]] = np.repeat(M, N, 0)
    big[:, M.shape[1]:] = F[r, :, inv[r, b]].reshape(-1, len(ST_COLS))
    kw = {} if threads is None else {"num_threads": threads}
    return _softmax_rows(model.predict(big, **kw).reshape(len(M), N), sizes), r, b, t


def make_fast(model, n_feats: int) -> FastTrees:
    return FastTrees(model, n_feats, n_feats + len(MS.JOINT_COLS))


def simulate_joint(model, R: MS.Races, race_ids, m, s, wbin, donors: Donors, n_draw: int,
                   floor: float | None = None, fast: FastTrees | None = None) -> np.ndarray:
    """案C の P(1着=i, 決まり手=t)（(n,6,5)）。m・s は STモデルの中心と幅（艇番順）。そのレースの結果は受け取らない。
    floor を渡すと ST をその値より小さくしない（0.0 ならフライングを作らない）。
    大量のレースは scripts/experiment_sim_fast.py（同じ値を返す速い版）を使う。"""
    out = np.zeros((R.n, 6, MS.NT), np.float32)
    od = position_order(R.course)
    mp, sp = to_pos(m, od), to_pos(s, od)
    fast = fast or make_fast(model, len(R.feats))
    for a in range(0, R.n, 50):
        ix = np.arange(a, min(a + 50, R.n))
        ST, W = draw_st(race_ids[ix], mp[ix], sp[ix], wbin[ix], donors, n_draw)
        if floor is not None:
            ST = np.maximum(ST, floor)
        p, r, b, t = joint_given_st(None, R.subset(ix), od[ix], ST, fast=fast)
        out[ix[r], b, t] = (p * W[r]).sum(1)
    return out


def sample_orders(p, r, b, t, W, p2, p3, n: int, rng) -> np.ndarray:
    """確かめ用：ST の1回ごとに 1着・決まり手 → 2着 → 3着 まで抜き出して数えた3連単の割合 (n,120)。"""
    from . import combos
    idx = {q: k for k, q in enumerate(combos.PERMS)}
    out = np.zeros((n, 120))
    N = p.shape[1]
    for q in range(n):
        rows = np.flatnonzero(r == q)
        cum = np.cumsum(p[rows], 0)
        pick = np.minimum((rng.random(N) * cum[-1] > cum).sum(0), len(rows) - 1)
        i, tt = b[rows][pick], t[rows][pick]
        c2 = np.cumsum(p2[q, i, :, tt], 1)
        j = np.minimum((rng.random(N)[:, None] * c2[:, -1:] > c2).sum(1), 5)
        c3 = np.cumsum(p3[q, i, j, :, tt], 1)
        k = np.minimum((rng.random(N)[:, None] * c3[:, -1:] > c3).sum(1), 5)
        key = np.array([idx.get((x, y, z), -1) for x in range(6) for y in range(6) for z in range(6)])
        np.add.at(out[q], key[i * 36 + j * 6 + k], W[q])
    return out
