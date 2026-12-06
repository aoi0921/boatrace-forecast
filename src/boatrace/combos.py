"""各艇の確率 → 券種ごとの組み合わせ確率への変換。

券種と組み合わせの数:
  2連複 15通り（1・2着の2艇、順不同）／3連複 20通り（1〜3着の3艇、順不同）／3連単 120通り（1〜3着、順番どおり）

- pair_from_top2: 各艇の「2着以内に入る確率」q から、組 {i,j} の確率を q_i×q_j に比例させる（2連複で採用）。
- pair_from_win (ハービル法): 各艇の「1着になる確率」p から P(i1着,j2着) = p_i × p_j / (1 - p_i)。
- trifecta_from_win: ハービル法を3着まで伸ばしたもの。2着・3着は p をべき乗（γ2, γ3）で調整する
  （ハービル法そのままだと、本命が2・3着に入る確率を高く見積もりすぎることが知られているため）。
  γ は学習期間の最後の半年で決める。γ=1 ならハービル法そのもの。
- trio_from_trifecta: 3連単120通りを、3艇の組ごとに足して3連複20通りにする。
"""
import itertools

import numpy as np

PAIRS = list(itertools.combinations(range(6), 2))        # 2連複 15通り（艇番0〜5＝1〜6号艇）
TRIOS = list(itertools.combinations(range(6), 3))        # 3連複 20通り
PERMS = list(itertools.permutations(range(6), 3))        # 3連単 120通り

PAIR_LABELS = [f"{i + 1}-{j + 1}" for i, j in PAIRS]
TRIO_LABELS = [f"{i + 1}-{j + 1}-{k + 1}" for i, j, k in TRIOS]
PERM_LABELS = [f"{i + 1}-{j + 1}-{k + 1}" for i, j, k in PERMS]

# 券種名 → (公式の券種名, 組み合わせの表記一覧)
BET_TYPES = {
    "nirenpuku": ("2連複", PAIR_LABELS),
    "sanrenpuku": ("3連複", TRIO_LABELS),
    "sanrentan": ("3連単", PERM_LABELS),
}

_TRIO_INDEX = {t: n for n, t in enumerate(TRIOS)}
_PERM_TO_TRIO = np.array([_TRIO_INDEX[tuple(sorted(p))] for p in PERMS])


def pair_from_top2(q: np.ndarray) -> np.ndarray:
    """q: (レース数, 6)。戻り値: (レース数, 15)。"""
    s = np.stack([q[:, i] * q[:, j] for i, j in PAIRS], axis=1)
    return s / s.sum(axis=1, keepdims=True)


def pair_from_win(p: np.ndarray) -> np.ndarray:
    p = p / p.sum(axis=1, keepdims=True)
    one_minus = np.clip(1 - p, 1e-6, None)
    s = np.stack([p[:, i] * p[:, j] / one_minus[:, i] + p[:, j] * p[:, i] / one_minus[:, j] for i, j in PAIRS],
                 axis=1)
    return s / s.sum(axis=1, keepdims=True)


def trifecta_from_win(p: np.ndarray, gamma2: float = 1.0, gamma3: float = 1.0) -> np.ndarray:
    """p: (レース数, 6) の1着確率。戻り値: (レース数, 120) の3連単確率（PERM_LABELS の順）。"""
    p = np.clip(p, 1e-9, None)
    p = p / p.sum(axis=1, keepdims=True)
    p2, p3 = p ** gamma2, p ** gamma3
    out = np.empty((p.shape[0], len(PERMS)))
    for n, (i, j, k) in enumerate(PERMS):
        second = p2[:, j] / (p2.sum(axis=1) - p2[:, i])
        third = p3[:, k] / (p3.sum(axis=1) - p3[:, i] - p3[:, j])
        out[:, n] = p[:, i] * second * third
    return out / out.sum(axis=1, keepdims=True)


def trio_from_trifecta(t: np.ndarray) -> np.ndarray:
    """(レース数, 120) → (レース数, 20)。"""
    out = np.zeros((t.shape[0], len(TRIOS)))
    np.add.at(out.T, _PERM_TO_TRIO, t.T)
    return out


def drop_boats(probs: np.ndarray, labels: list[str], boats: set[int]) -> np.ndarray:
    """欠場の艇を含む組を0にして、残りで合計1に配り直す（1レース分の確率）。"""
    if not boats:
        return probs
    keep = np.array([not ({int(x) for x in lab.split("-")} & boats) for lab in labels])
    p = np.where(keep, probs, 0.0)
    return p / p.sum() if p.sum() > 0 else probs
