"""予測確率の後からの補正（予想AI 段階3：反省ノートの対策を確率に反映する）。

モデル（LightGBM）は作り直さず、出てきた確率だけを少し直す。補正の値は「評価する期間より前」の
結果だけで fit() が決め、apply() はレース前に分かる情報（df の進入コース・順位・場）と確率だけで動く。

補正の種類（parts で選ぶ。順番は C2 → C3 → C1 で掛ける）
  C2 場ごとの1コース補正：展示の進入が1コースの艇の1着確率の logit に、場ごとのずらし d_v を足す。
     2連複は「1コースの艇を含む組」に exp(e_v) を掛ける。件数の少ない場は n/(n+k) を掛けて0に縮める。
  C3 4〜6コースの補正：4〜6コースで 展示タイム・展示ST・モーターの順位のどれかが2以下の艇の
     1着確率の logit に d を足す。2連複は、その艇を含む組に exp(e×含む艇の数) を掛ける。
  C1 確率の鋭さ：1着確率を pw^a、2連複を pair^b にして、各レースで合計1にする（a,b>1 で本命寄り）。
  C1b 2連複だけの鋭さ：C1 の a を1（1着確率・3連複・3連単は変えない）に固定し、b だけ決める。
logit のずらしの後は、各レースで6艇の合計を1にそろえる。

入力の形（本番の predict.race_probs から呼べるように）
  df  : 1レース6行（1〜6号艇の順）を並べた表。使う列は venue_code, course, ex_time_rank, st_rank, motor_rank。
  pw  : (レース数, 6) の1着確率、pair : (レース数, 15) の2連複確率（combos.PAIRS の順）。
戻り値の params は JSON にできる dict（数値と文字列だけ）。
"""
import numpy as np

from . import combos

EPS = 1e-9
OUTSIDE_RANK_MAX = 2  # C3：6艇中この順位以内を「良い」とみなす（反省ノートの条件と同じ）
_PAIR_I = np.array([i for i, _ in combos.PAIRS])
_PAIR_J = np.array([j for _, j in combos.PAIRS])
_PERM_INDEX = {p: n for n, p in enumerate(combos.PERMS)}


# ---------------------------------------------------------------- 条件（レース前に分かる情報だけ）
def _mat(df, col) -> np.ndarray:
    return df[col].to_numpy(dtype=float).reshape(-1, 6)


def course1_mask(df) -> np.ndarray:
    """(レース数, 6)：展示の進入が1コースの艇。"""
    return _mat(df, "course") == 1


def outside_good_mask(df) -> np.ndarray:
    """(レース数, 6)：4〜6コースで、展示タイム・展示ST・モーターのどれかが6艇中2位以内の艇。順位が空なら対象外。"""
    c = _mat(df, "course")
    good = np.zeros_like(c, dtype=bool)
    for col in ("ex_time_rank", "st_rank", "motor_rank"):
        r = _mat(df, col)
        good |= np.nan_to_num(r, nan=99) <= OUTSIDE_RANK_MAX
    return (c >= 4) & good


def race_venue(df) -> np.ndarray:
    return df["venue_code"].to_numpy(dtype=float).reshape(-1, 6)[:, 0].astype(int)


# ---------------------------------------------------------------- 変換
def _norm(x: np.ndarray) -> np.ndarray:
    return x / x.sum(axis=1, keepdims=True)


def shift_win(pw: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """艇ごとの1着確率の logit に shift（同じ形）を足し、各レースで合計1にする。"""
    p = np.clip(pw, 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p)) + shift
    return _norm(1 / (1 + np.exp(-z)))


def pair_factor(boat_shift: np.ndarray) -> np.ndarray:
    """艇ごとの対数の係数 (レース数,6) → 組ごとの係数 exp(係数_i + 係数_j) (レース数,15)。"""
    return np.exp(boat_shift[:, _PAIR_I] + boat_shift[:, _PAIR_J])


def power(p: np.ndarray, a: float) -> np.ndarray:
    return _norm(np.clip(p, EPS, None) ** a)


def _shifts(params: dict, df) -> tuple[np.ndarray, np.ndarray]:
    """params と df から、艇ごとの (1着の logit のずらし, 2連複の対数の係数) を作る。"""
    n = len(df) // 6
    sw, sp = np.zeros((n, 6)), np.zeros((n, 6))
    if "c2" in params:
        venue = race_venue(df)
        m1 = course1_mask(df)
        dv = np.array([params["c2"]["win"].get(str(v), 0.0) for v in venue])
        ev = np.array([params["c2"]["pair"].get(str(v), 0.0) for v in venue])
        sw += m1 * dv[:, None]
        sp += m1 * ev[:, None]
    if "c3" in params:
        mo = outside_good_mask(df)
        sw += mo * params["c3"]["win"]
        sp += mo * params["c3"]["pair"]
    return sw, sp


def apply(params: dict, df, pw: np.ndarray, pair: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """補正後の (1着確率, 2連複確率)。3連単・3連複は、戻り値の1着確率から combos.trifecta_from_win で作る。"""
    pw, pair = np.asarray(pw, dtype=float), np.asarray(pair, dtype=float)
    if not params:
        return pw, pair
    if "c2" in params or "c3" in params:  # C1（鋭さ）だけなら df は使わない
        sw, sp = _shifts(params, df)
        pw = shift_win(pw, sw)
        pair = _norm(pair * pair_factor(sp))
    if "c1" in params:
        pw = power(pw, params["c1"]["a"])
        pair = power(pair, params["c1"]["b"])
    return pw, pair


# ---------------------------------------------------------------- 当てはめ（過去の結果だけを使う）
def outcomes(df) -> dict:
    """df の着順（res_rank）から、レースごとの1着・2連複・3連単の正解の位置を作る。分からないレースは -1。
    fit() は評価期間より前の df だけを渡すこと（ここで結果を使うのは補正の値を決めるためだけ）。"""
    rank = np.nan_to_num(_mat(df, "res_rank"), nan=0).astype(int)
    n = rank.shape[0]
    win, pair, tri = np.full(n, -1), np.full(n, -1), np.full(n, -1)
    pair_index = {p: k for k, p in enumerate(combos.PAIRS)}
    for r in range(n):
        pos = [np.flatnonzero(rank[r] == k) for k in (1, 2, 3)]
        if any(len(x) != 1 for x in pos):  # 同着・失格などで1〜3着が1艇ずつ決まらないレースは使わない
            continue
        a, b, c = (int(x[0]) for x in pos)
        win[r], pair[r], tri[r] = a, pair_index[tuple(sorted((a, b)))], _PERM_INDEX[(a, b, c)]
    return {"win": win, "pair": pair, "tri": tri}


def nll(p: np.ndarray, idx: np.ndarray) -> float:
    """正解の位置 idx の確率の −log の平均（idx=-1 の行は除く）。"""
    ok = idx >= 0
    return float(-np.log(np.clip(p[ok, idx[ok]], EPS, None)).mean())


def _golden(f, lo: float, hi: float, tol: float = 1e-3) -> float:
    """1変数の最小化（黄金分割法）。"""
    g = (np.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return round((a + b) / 2, 4)


def _fit_shift(pw, pair, mask_w, mask_p, y, rows) -> tuple[float, float]:
    """rows のレースで、mask の艇に足すずらし（1着用・2連複用）を対数損失が最小になるように決める。"""
    if not rows.any():
        return 0.0, 0.0
    d = _golden(lambda s: nll(shift_win(pw[rows], s * mask_w[rows]), y["win"][rows]), -2, 2)
    e = _golden(lambda s: nll(_norm(pair[rows] * pair_factor(s * mask_p[rows])), y["pair"][rows]), -2, 2)
    return d, e


def fit(df, pw: np.ndarray, pair: np.ndarray, gamma: tuple[float, float], parts=("c1", "c2", "c3"),
        k_venue: float = 500.0, grid=None) -> dict:
    """補正の値を決める。df・pw・pair は「評価する期間より前」のレースだけ（同じ並び）。
    gamma：3連単を作るときの meta["gamma"]（C1 の a は3連単の対数損失が最小になる値で選ぶ）。
    k_venue：C2 の縮め方。場のレース数 n に n/(n+k) を掛ける（少ない場ほど0に近づく）。"""
    y = outcomes(df)
    params: dict = {}
    if "c2" in parts:
        venue = race_venue(df)
        m1 = course1_mask(df).astype(float)
        win, pr, cnt = {}, {}, {}
        for v in sorted(set(venue)):
            rows = venue == v
            d, e = _fit_shift(pw, pair, m1, m1, y, rows & (y["win"] >= 0))
            n = int((rows & (y["win"] >= 0)).sum())
            w = n / (n + k_venue)
            win[str(v)], pr[str(v)], cnt[str(v)] = round(d * w, 4), round(e * w, 4), n
        params["c2"] = {"win": win, "pair": pr, "n": cnt, "k": k_venue}
    if "c3" in parts:
        cur_w, cur_p = apply(params, df, pw, pair)  # C2 を先に掛けた確率の上で決める
        mo = outside_good_mask(df).astype(float)
        d, e = _fit_shift(cur_w, cur_p, mo, mo, y, y["win"] >= 0)
        params["c3"] = {"win": d, "pair": e, "rank_max": OUTSIDE_RANK_MAX}
    if "c1" in parts or "c1b" in parts:
        cur_w, cur_p = apply(params, df, pw, pair)
        grid = grid if grid is not None else np.round(np.arange(0.70, 1.705, 0.02), 2)
        ll_b = {float(b): nll(power(cur_p, b), y["pair"]) for b in grid}
        a = 1.0
        if "c1" in parts:
            ll_a = {float(a): nll(combos.trifecta_from_win(power(cur_w, a), *gamma), y["tri"]) for a in grid}
            a = min(ll_a, key=ll_a.get)
        params["c1"] = {"a": a, "b": min(ll_b, key=ll_b.get)}
    return params
