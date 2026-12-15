"""段階型モデル（方式 "stage"。2026-12-15 実験2で採用候補。docs/experiments.md）。

1着の確率は今の1着モデル（2値）のまま使い、2着・3着を Harville 法ではなく直接学ぶ：
  ST2：1着の艇 i が決まったときの、残り5艇の中で j が2着になる確率 P(j|i)
  ST3：1・2着の艇 i, j が決まったときの、残り4艇の中で k が3着になる確率 P(k|i,j)
  3連単 P(i,j,k) = P(i 1着) × P(j|i) × P(k|i,j)。3連複は3連単を足し、2連複は3連単の1・2着の組で足す。
学習：「残りの艇の中でのソフトマックス」の独自の目的関数（LightGBM の objective に関数を渡す。出力は生の点数）。
特徴量：今の特徴量（meta["features"]）＋先に入った艇の 進入コース・級別・全国勝率・展示タイム順位・展示ST順位、
        と自分とのコースの差。どれもレース前に分かる値。実際の着順は学習のラベルを作るときだけ使う。
予測：先に入る艇の全ての並び（2着は6通り、3着は30通り）について予測するので、実際の着順は使わない。
前提：データは1レース6行ずつ、艇番順に並ぶ（features.build → keep_full_races、predict_day と同じ並び）。
"""
import itertools

import lightgbm as lgb
import numpy as np

from . import combos

STAGES = (2, 3)
W_COLS = ["course", "class_rank", "nat_win_rate", "ex_time_rank", "st_rank"]
_PAIR_INDEX = {p: n for n, p in enumerate(combos.PAIRS)}
_PERM_TO_PAIR = np.array([_PAIR_INDEX[tuple(sorted(p[:2]))] for p in combos.PERMS])
_PERM_I = np.array([p[0] for p in combos.PERMS])
_PERM_J = np.array([p[1] for p in combos.PERMS])
_PERM_K = np.array([p[2] for p in combos.PERMS])


def softmax(s: np.ndarray, tau: float = 1.0) -> np.ndarray:
    z = tau * (s - s.max(axis=1, keepdims=True))
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- 目的関数（グループ g 行ずつのソフトマックス）
def softmax_obj(g: int):
    def f(preds, ds):
        y = ds.get_label().reshape(-1, g)
        p = softmax(preds.reshape(-1, g))
        ok = (y.sum(1) == 1)[:, None]          # 正解が1艇に決まるグループだけ学ぶ
        grad = np.where(ok, p - y, 0.0)
        hess = np.where(ok, np.maximum(p * (1 - p), 1e-6), 1e-6)
        return grad.ravel(), hess.ravel()
    return f


def softmax_eval(g: int):
    def f(preds, ds):
        y = ds.get_label().reshape(-1, g)
        p = softmax(preds.reshape(-1, g))
        ok = y.sum(1) == 1
        return "grp_nll", float(-np.log(np.clip((p * y).sum(1)[ok], 1e-12, None)).mean()), False
    return f


# ---------------------------------------------------------------- 行づくり
def cond_cols(stage: int) -> list[str]:
    tags = ["w"] if stage == 2 else ["w", "s"]
    return [f"{t}_{c}" for t in tags for c in W_COLS + ["rel"]]


def cond_frame(X, race_rows: np.ndarray, cand: np.ndarray, given: list[np.ndarray], src):
    """候補の艇の行（race_rows*6+cand。位置で数える）の特徴量に、先に入った艇（given の各艇の位置0〜5）の情報を足す。
    src は元の表（6行ずつ。W_COLS を持つ）、X は src の特徴量の列（同じ並び）。"""
    out = X.iloc[race_rows * 6 + cand].reset_index(drop=True)
    own_c = src["course"].to_numpy(float)[race_rows * 6 + cand]
    for n, g in enumerate(given):
        tag = "w" if n == 0 else "s"
        idx = race_rows * 6 + g
        for c in W_COLS:
            out[f"{tag}_{c}"] = src[c].to_numpy(float)[idx]
        out[f"{tag}_rel"] = own_c - out[f"{tag}_course"].to_numpy()
    return out


def train_rows(src, X, stage: int):
    """学習用：着順が決まるレースで、2着なら1着以外の5艇、3着なら1・2着以外の4艇。ラベル＝その着か。"""
    rank = np.nan_to_num(src["res_rank"].to_numpy(float), nan=0).reshape(-1, 6)
    need = [1, 2] if stage == 2 else [1, 2, 3]
    ok = np.all([(rank == k).sum(1) == 1 for k in need], axis=0)
    r = np.flatnonzero(ok)
    given = [(rank[r] == k).argmax(1) for k in range(1, stage)]
    g = 7 - stage
    taken = np.zeros((len(r), 6), bool)
    for gv in given:
        taken[np.arange(len(r)), gv] = True
    cand = np.argsort(taken, axis=1, kind="stable")[:, :g]        # 残りの艇（艇番順）
    rr = np.repeat(r, g)
    frame = cond_frame(X, rr, cand.ravel(), [np.repeat(gv, g) for gv in given], src)
    y = (rank[rr, cand.ravel()] == stage).astype(float)
    return frame, y


def predict_cond(model, src, X, stage: int, threads: int | None = None) -> np.ndarray:
    """先に入る艇の全ての並びについて、残りの艇の中での確率。stage=2 → (n,6,6)、stage=3 → (n,6,6,6)。"""
    n = len(src) // 6
    r = np.arange(n)
    g = 7 - stage
    out = np.zeros((n, 6, 6) if stage == 2 else (n, 6, 6, 6))
    orders = [(i,) for i in range(6)] if stage == 2 else list(itertools.permutations(range(6), 2))
    kw = {} if threads is None else {"num_threads": threads}
    for od in orders:
        cand = np.array([b for b in range(6) if b not in od])
        rr = np.repeat(r, g)
        frame = cond_frame(X, rr, np.tile(cand, n), [np.full(len(rr), b) for b in od], src)
        p = softmax(model.predict(frame, **kw).reshape(n, g))
        if stage == 2:
            out[:, od[0], cand] = p
        else:
            out[:, od[0], od[1], cand] = p
    return out


# ---------------------------------------------------------------- 学習
def fit(train, feats: list[str], cats: list[str], params: dict, stage: int, valid=None, rounds: int = 3000):
    """段階型モデルを1つ学習する。valid を渡すと早めの打ち切りで本数を決める（best_iteration）。"""
    g = 7 - stage
    cols = feats + cond_cols(stage)
    p = dict(params, objective=softmax_obj(g), metric="None")
    x, y = train_rows(train, train[feats], stage)
    dtr = lgb.Dataset(x[cols], y, categorical_feature=[c for c in cats if c in cols], free_raw_data=False)
    if valid is None:
        return lgb.train(p, dtr, num_boost_round=rounds)
    xv, yv = train_rows(valid, valid[feats], stage)
    dva = lgb.Dataset(xv[cols], yv, reference=dtr)
    return lgb.train(p, dtr, num_boost_round=rounds, valid_sets=[dva], feval=softmax_eval(g),
                     callbacks=[lgb.early_stopping(100, verbose=False)])


# ---------------------------------------------------------------- 確率
def trifecta(pw: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """pw (n,6)、p2 (n,6,6)、p3 (n,6,6,6) → 3連単 (n,120)（combos.PERMS の順、各レースで合計1）。"""
    pw = np.clip(pw, 1e-9, None)
    pw = pw / pw.sum(1, keepdims=True)
    t = pw[:, _PERM_I] * p2[:, _PERM_I, _PERM_J] * p3[:, _PERM_I, _PERM_J, _PERM_K]
    return t / t.sum(1, keepdims=True)


def pair_from_tri(tri: np.ndarray) -> np.ndarray:
    out = np.zeros((tri.shape[0], len(combos.PAIRS)))
    np.add.at(out.T, _PERM_TO_PAIR, tri.T)
    return out


def race_trifecta(models: dict, src, X, pw: np.ndarray) -> np.ndarray:
    """models = {"stage2": Booster, "stage3": Booster}。src は W_COLS を持つ元の表、X は特徴量（同じ並び）。"""
    p2 = predict_cond(models["stage2"], src, X, 2)
    p3 = predict_cond(models["stage3"], src, X, 3)
    return trifecta(pw, p2, p3)
