"""実験用（2026-12-26）：3連単の組（1〜3着の並び）どうしを直接比べて学ぶ「並べ直し」。本番では使っていない。

土台の3連単（n,120）の上位N組を1つの集まりとし、log P を出発点に上乗せの点数 f を LightGBM で学ぶ。
  softmax … 集まりの中のソフトマックスの対数損失（stage.softmax_obj）
  lambda  … lambdarank（正解の組=1）。確率に戻すときは点数全体に温度を掛ける
どちらも上位N組の確率の合計は土台のまま、中の配分だけを変える。材料はレース前に分かる値と土台の確率だけ。
"""
import lightgbm as lgb
import numpy as np

from . import combos, stage

PERMS = np.array(combos.PERMS)
I, J, K = PERMS.T
_TRIO = {t: n for n, t in enumerate(combos.TRIOS)}
_PAIR = {t: n for n, t in enumerate(combos.PAIRS)}
P2T = np.array([_TRIO[tuple(sorted(p))] for p in combos.PERMS])
P2P = np.array([_PAIR[tuple(sorted(p[:2]))] for p in combos.PERMS])
REST = np.array([[b for b in range(6) if b not in p] for p in combos.PERMS])
BOAT = ["course", "class_rank", "nat_rate_gap", "ex_time_diff", "ex_time_rank", "st_rank", "motor_rank", "p_win_rank"]
DIFF = ["course", "class_rank", "nat_rate_gap", "ex_time_diff", "st_rank"]
PROB = (["lpD", "lpA", "lpB", "rkD", "rkA", "rkB"] + [f"{m}_{s}" for m in "AB" for s in ("p1", "p2", "p3")]
        + ["gap_top", "top_p", "lp_trio", "lp_pair", "rk_first"])
SHAPE = ([f"{t}_{c}" for t in "ijk" for c in BOAT] + [f"{t}_{c}" for t in ("i_j", "j_k") for c in DIFF]
         + ["k_rest_rate", "k_rest_ex", "k_rest_st", "venue"])
PARAMS = dict(learning_rate=0.05, num_leaves=15, min_data_in_leaf=1000, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=10.0, verbose=-1)


def names(boats: bool) -> list[str]:
    return PROB + (SHAPE if boats else [])


def _lg(p):
    return np.log(np.clip(p, 1e-9, None))


def decompose(tri):
    """3連単 (n,120) → 組ごとの P(i)・P(j|i)・P(k|i,j)（各 (n,120)）と P(i) (n,6)。"""
    t = np.asarray(tri, float)
    pij = np.zeros((len(t), 36))
    np.add.at(pij.T, I * 6 + J, t.T)
    pi = pij.reshape(-1, 6, 6).sum(2)
    a, b = pi[:, I], pij[:, I * 6 + J]
    return a, b / np.clip(a, 1e-300, None), t / np.clip(b, 1e-300, None), pi


def ranks(t):
    r = np.empty(t.shape, np.float32)
    np.put_along_axis(r, np.argsort(-t, 1, kind="stable"), np.arange(1, t.shape[1] + 1, dtype=np.float32)[None], 1)
    return r


def _matrix(D, A, B, X, venue, top, boats):
    r = np.arange(len(D))[:, None]
    at = lambda M: M[r, top]  # noqa: E731
    cols = [at(_lg(D)), at(_lg(A)), at(_lg(B)), at(ranks(D)), at(ranks(A)), at(ranks(B))]
    for M in (A, B):
        cols += [at(_lg(q)) for q in decompose(M)[:3]]
    trio, pair = np.zeros((len(D), 20)), np.zeros((len(D), 15))
    np.add.at(trio.T, P2T, np.asarray(D, float).T)
    np.add.at(pair.T, P2P, np.asarray(D, float).T)
    mx = D.max(1, keepdims=True)
    cols += [cols[0] - _lg(mx), np.broadcast_to(mx, top.shape), _lg(trio)[r, P2T[top]], _lg(pair)[r, P2P[top]],
             ranks(decompose(D)[3])[r, I[top]]]
    if boats:
        c = {b: n for n, b in enumerate(BOAT)}
        v = [X[r, w[top]] for w in (I, J, K)]                     # (n,N,8)
        cols += [q[:, :, n] for q in v for n in range(len(BOAT))]
        cols += [a[:, :, c[d]] - b[:, :, c[d]] for a, b in ((v[0], v[1]), (v[1], v[2])) for d in DIFF]
        rest = X[r[:, :, None], REST[top]]                        # (n,N,3,8)
        for d, sg in (("nat_rate_gap", 1), ("ex_time_diff", -1), ("st_rank", -1)):
            z = rest[:, :, :, c[d]] * sg
            m = np.where(np.isnan(z), -np.inf, z).max(2)
            cols.append(v[2][:, :, c[d]] - np.where(np.isinf(m), np.nan, m) * sg)
        cols.append(np.broadcast_to(venue[:, None], top.shape))
    return cols


def top_n(D, n):
    return np.argsort(-np.asarray(D), 1, kind="stable")[:, :n]


def matrix(D, A, B, X, venue, top, boats, chunk=4000):
    """材料の表 (レース×N, 列) float32。メモリを抑えるため少しずつ作る。"""
    n, N = top.shape
    out = np.empty((n * N, len(names(boats))), np.float32)
    for s in range(0, n, chunk):
        e = slice(s, min(n, s + chunk))
        for q, col in enumerate(_matrix(D[e], A[e], B[e], X[e], venue[e], top[e], boats)):
            out[e.start * N:e.stop * N, q] = np.asarray(col, np.float32).ravel()
    return out


def dataset(d, N, boats, ref=None, group=False):
    """d＝{D,A,B,X,venue,y}。正解が上位N組に入るレースだけを学習・打ち切りの判断に使う。"""
    top = top_n(d["D"], N)
    ok = np.flatnonzero((top == d["y"][:, None]).any(1))
    top = top[ok]
    M = matrix(*(d[k][ok] for k in ("D", "A", "B", "X", "venue")), top, boats)
    lab = (top == d["y"][ok, None]).astype(np.float32).ravel()
    ds = lgb.Dataset(M, lab, init_score=M[:, 0].astype(float), feature_name=names(boats), reference=ref,
                     categorical_feature=["venue"] if boats else [], group=np.full(len(ok), N) if group else None)
    ds.construct()
    return ds, len(ok), M.nbytes


def fit(tr, N, seed, kind="softmax", boats=True, valid=None, rounds=2000, threads=8):
    p = dict(PARAMS, seed=seed, num_threads=threads)
    lam = kind == "lambda"
    if lam:
        p.update(objective="lambdarank", lambdarank_truncation_level=3, metric="ndcg", eval_at=[3])   # bagging_by_query は学習側の点数が予測と合わなくなるので使わない（rl_diag.log）
    else:
        p.update(objective=stage.softmax_obj(N), metric="None")
    ds, n, nb = dataset(tr, N, boats, group=lam)
    info = {"n_train": n, "bytes": nb}
    if valid is None:
        return lgb.train(p, ds, num_boost_round=max(rounds, 1)), info
    dv, info["n_valid"], _ = dataset(valid, N, boats, ref=ds, group=lam)
    hist = {}
    b = lgb.train(p, ds, num_boost_round=rounds, valid_sets=[dv], feval=None if lam else stage.softmax_eval(N),
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.record_evaluation(hist)])
    return b, info


def scores(model, d, N, boats=True, rounds=None, threads=8, chunk=8000):
    """上位N組の位置と点数（log P＋上乗せ）。正解は使わない。"""
    top = top_n(d["D"], N)
    out = np.empty(top.shape)
    for s in range(0, len(top), chunk):
        e = slice(s, s + chunk)
        M = matrix(*(d[k][e] for k in ("D", "A", "B", "X", "venue")), top[e], boats)
        out[e] = (model.predict(M, num_iteration=rounds, num_threads=threads) + M[:, 0]).reshape(-1, N)
    return top, out


def rebuild(D, top, s, tau=1.0):
    """上位N組の確率の合計は土台のまま、中の配分を softmax(tau×点数) にする。"""
    p = np.asarray(D, float).copy()
    p /= p.sum(1, keepdims=True)
    mass = np.take_along_axis(p, top, 1).sum(1, keepdims=True)
    np.put_along_axis(p, top, mass * stage.softmax(s, tau), 1)
    return p.astype(np.float32)
