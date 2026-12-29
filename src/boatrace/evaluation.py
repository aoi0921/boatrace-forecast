"""共通の評価（2026-12-21。CLAUDE.md「予測の改良の進め方」）。

どの案（今の本番・多段モデル・シミュレーション・組み合わせ）も、この関数で同じように評価する。
入力は「組み合わせの確率」と「正解の組の位置」だけなので、モデルの作り方には依存しない。

  probs : (レース数, 組の数) 各行の合計は1（2連複15・3連複20・3連単120。並びは combos の *_LABELS）
  y     : (レース数,) 正解の組の位置。正解の組が1つに決まらないレース（同着・不成立など）は -1 にして除く
  days  : (レース数,) レースの日付（日単位ブートストラップに使う）

指標（3連単を中心に、3券種とも）
  top1 / top3 / top10 … 予測の上位k組に正解が入る割合
  logloss            … 正解の組の確率の対数の平均の符号を変えたもの（小さいほど良い）
  brier              … 全ての組の（確率 − 正解なら1、それ以外0）の二乗の和の平均（小さいほど良い。0〜2）
  mrr                … 正解の組の予測順位の逆数の平均（1に近いほど良い）
  ece                … 確率の区間ごとの |実際の割合 − 予測の平均| を、組の数で重み付けして平均（小さいほど良い）
  first / second / third（3連単だけ）… 1着の予測（各艇の1着確率の最大）の当たり、
                       実際の1着を与えたときの2着の予測の当たり、実際の1・2着を与えたときの3着の予測の当たり
"""
from __future__ import annotations

import numpy as np

from . import combos

PER_RACE = ("top1", "top3", "top10", "logloss", "brier", "mrr")
# 確率の区間（組1つあたりの確率。3連単の小さい確率も見分けられるよう細かめ）
RELIABILITY_BINS = np.array([0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0001])

_PERM_I = np.array([p[0] for p in combos.PERMS])
_PERM_J = np.array([p[1] for p in combos.PERMS])
_PERM_K = np.array([p[2] for p in combos.PERMS])
_PERM_INDEX = {p: n for n, p in enumerate(combos.PERMS)}
_PAIR_INDEX = {p: n for n, p in enumerate(combos.PAIRS)}
_TRIO_INDEX = {p: n for n, p in enumerate(combos.TRIOS)}


# ---------------------------------------------------------------- 正解の位置
def truth_index(order: np.ndarray, bet_type: str) -> np.ndarray:
    """着順の艇（(レース数, 3) 以上、1着・2着・3着の艇番1〜6。分からないところは0か欠損）→ 正解の組の位置（無ければ -1）。"""
    order = np.nan_to_num(np.asarray(order, float), nan=0).astype(int)
    out = np.full(len(order), -1)
    for n, row in enumerate(order):
        a, b, c = (int(x) - 1 for x in (list(row[:3]) + [0, 0, 0])[:3])   # 3艇そろわないレースは -1 のまま
        if bet_type == "nirenpuku" and min(a, b) >= 0 and a != b:
            out[n] = _PAIR_INDEX[tuple(sorted((a, b)))]
        elif bet_type == "sanrenpuku" and min(a, b, c) >= 0 and len({a, b, c}) == 3:
            out[n] = _TRIO_INDEX[tuple(sorted((a, b, c)))]
        elif bet_type == "sanrentan" and min(a, b, c) >= 0 and len({a, b, c}) == 3:
            out[n] = _PERM_INDEX[(a, b, c)]
    return out


# ---------------------------------------------------------------- レースごとの値
def per_race(probs: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """正解が決まるレースだけの、レースごとの指標（平均すると全体の値になる）。"""
    ok = y >= 0
    p, t = np.asarray(probs, float)[ok], y[ok]
    r = np.arange(len(t))
    pt = p[r, t]
    rank = (p > pt[:, None]).sum(1) + 1          # 同じ確率の組は正解に有利に数える（並べ方で変わらないように）
    onehot = np.zeros_like(p)
    onehot[r, t] = 1
    return {
        "top1": (rank <= 1).astype(float), "top3": (rank <= 3).astype(float), "top10": (rank <= 10).astype(float),
        "logloss": -np.log(np.clip(pt, 1e-12, None)), "brier": ((p - onehot) ** 2).sum(1), "mrr": 1.0 / rank,
    }


def reliability(probs: np.ndarray, y: np.ndarray, bins: np.ndarray = RELIABILITY_BINS) -> list[dict]:
    """確率の区間ごとの、組の数・予測の平均・実際に当たった割合・実際÷予測。"""
    ok = y >= 0
    p = np.asarray(probs, float)[ok]
    hit = np.zeros_like(p)
    hit[np.arange(len(p)), y[ok]] = 1
    p, hit = p.ravel(), hit.ravel()
    idx = np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2)
    rows = []
    for b in range(len(bins) - 1):
        m = idx == b
        if not m.any():
            continue
        pred, act = float(p[m].mean()), float(hit[m].mean())
        rows.append({"from": float(bins[b]), "to": float(min(bins[b + 1], 1.0)), "n": int(m.sum()),
                     "pred": pred, "actual": act, "ratio": act / pred if pred > 0 else None})
    return rows


def ece(probs: np.ndarray, y: np.ndarray) -> float:
    rows = reliability(probs, y)
    total = sum(r["n"] for r in rows)
    return float(sum(r["n"] * abs(r["actual"] - r["pred"]) for r in rows) / total) if total else float("nan")


def placing(tri: np.ndarray, order: np.ndarray) -> dict[str, float]:
    """3連単の確率から、1着・2着（実際の1着を与えて）・3着（実際の1・2着を与えて）の予測の当たり。"""
    order = np.nan_to_num(np.asarray(order, float), nan=0).astype(int) - 1
    ok = (order[:, :3] >= 0).all(1)
    t, o = np.asarray(tri, float)[ok], order[ok]
    n = len(t)
    win = np.zeros((n, 6))
    np.add.at(win.T, _PERM_I, t.T)
    first = win.argmax(1) == o[:, 0]
    sec = np.zeros((n, 6))
    m1 = _PERM_I[None, :] == o[:, :1]
    np.add.at(sec.T, _PERM_J, np.where(m1, t, 0).T)
    second = sec.argmax(1) == o[:, 1]
    thi = np.zeros((n, 6))
    m12 = m1 & (_PERM_J[None, :] == o[:, 1:2])
    np.add.at(thi.T, _PERM_K, np.where(m12, t, 0).T)
    third = thi.argmax(1) == o[:, 2]
    return {"first": float(first.mean()), "second": float(second.mean()), "third": float(third.mean())}


# ---------------------------------------------------------------- まとめ
def summarize(probs: np.ndarray, y: np.ndarray, order: np.ndarray | None = None) -> dict:
    """全体の指標。3連単（120列）で order を渡すと1着・2着・3着の当たりも足す。"""
    pr = per_race(probs, y)
    out = {"n": int(len(pr["top1"]))}
    out.update({k: float(v.mean()) for k, v in pr.items()})
    out["ece"] = ece(probs, y)
    if order is not None and np.asarray(probs).shape[1] == 120:
        out.update(placing(probs, order))
    return out


def bootstrap_diff(a: dict[str, np.ndarray], b: dict[str, np.ndarray], days: np.ndarray,
                   n_boot: int = 1000, seed: int = 0) -> dict[str, dict]:
    """同じレース・同じ並びで作った2つの per_race の差（b − a）と、日単位で作り直した95%区間。
    days は per_race と同じ並び（正解が決まるレースだけ）の日付。"""
    days = np.asarray(days)
    uniq, inv = np.unique(days, return_inverse=True)
    rng = np.random.default_rng(seed)
    out = {}
    for k in PER_RACE:
        d = b[k] - a[k]
        s = np.bincount(inv, weights=d, minlength=len(uniq))
        c = np.bincount(inv, minlength=len(uniq)).astype(float)
        boots = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(uniq), len(uniq))
            w = np.bincount(pick, minlength=len(uniq))
            boots.append((s * w).sum() / (c * w).sum())
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[k] = {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi)}
    return out


def by_group(probs: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    """グループ（1着のコース・決まり手・場・3か月ごとなど）ごとの指標。groups は probs と同じ並び。"""
    ok = y >= 0
    g = np.asarray(groups)[ok]
    pr = per_race(probs, y)
    return {str(v): {"n": int((g == v).sum()), **{k: float(pr[k][g == v].mean()) for k in PER_RACE}}
            for v in np.unique(g)}
