"""実験用（2026-12-15）。段階型（ST）の本体は stage.py（本番の方式 "stage"）に移した。
：6艇を同時に比べて学ぶモデルと、2着・3着の確率の作り方。本番では使っていない。

前提：データは1レース g 行ずつ連続して並ぶ（features.build と keep_full_races の並び＝艇番順）。

目的関数（LightGBM の objective に関数を渡す。出力は生の点数 s。確率はレース内のソフトマックス exp(s)/Σexp(s)）
  softmax_obj(g)  1着をレース内のソフトマックスで学ぶ（条件付きロジット）。ラベルは1着=1。g=6。
                  2着・3着の段階型モデルでも、残りの艇（g=5・4）の中で同じ形で使う。
  pl_obj          Plackett–Luce（1〜3着の順番の尤度）。1着＝6艇のソフトマックス、2着＝残り5艇、3着＝残り4艇。
                  着順が決まらない段（失格・同着など）から先は数えない。ラベルは着順（1〜6、不明は0）。
確率の作り方
  harville_disc   1着確率 p から3連単：2着は p^g2、3着は p^g3 の割引（combos.trifecta_from_win と同じ）
  pair_from_tri   3連単 → 2連複（1・2着の2艇の組）。2着の割引をそろえた2連複になる
  stage_trifecta  P(i1着)×P(j2着|i1着)×P(k3着|i,j)。2着・3着は段階型モデルの確率
"""
import numpy as np

from . import combos
from .stage import (W_COLS, cond_cols, cond_frame, pair_from_tri, softmax, softmax_eval,  # noqa: F401
                    softmax_obj)
from .stage import predict_cond as stage_predict  # noqa: F401
from .stage import train_rows as stage_train_rows  # noqa: F401
from .stage import trifecta as stage_trifecta  # noqa: F401

# ---------------------------------------------------------------- 目的関数
def _pl_stages(rank: np.ndarray):
    """着順 (n,6) → 段ごとの (対象のレース, 勝った艇, 残りの艇の印)。前の段が決まらないレースは以降を数えない。"""
    n = rank.shape[0]
    alive = np.ones((n, 6), bool)
    okr = np.ones(n, bool)
    out = []
    for k in (1, 2, 3):
        hit = rank == k
        okr = okr & (hit.sum(1) == 1)
        out.append((okr.copy(), hit.argmax(1), alive.copy()))
        alive = alive & ~hit
    return out


def pl_obj(preds, ds):
    rank = ds.get_label().reshape(-1, 6)
    s = preds.reshape(-1, 6)
    grad, hess = np.zeros_like(s), np.zeros_like(s)
    rows = np.arange(len(s))
    for okr, a, alive in _pl_stages(rank):
        z = np.where(alive, s, -np.inf)
        p = softmax(z) * okr[:, None]
        y = np.zeros_like(s)
        y[rows[okr], a[okr]] = 1
        grad += p - y
        hess += p * (1 - p)
    return grad.ravel(), np.maximum(hess, 1e-6).ravel()


def pl_eval(preds, ds):
    """1着のレース内ソフトマックスの対数損失（早めの打ち切りの目安）。"""
    rank = ds.get_label().reshape(-1, 6)
    p = softmax(preds.reshape(-1, 6))
    ok = (rank == 1).sum(1) == 1
    return "win_nll", float(-np.log(np.clip((p * (rank == 1)).sum(1)[ok], 1e-12, None)).mean()), False


# ---------------------------------------------------------------- 確率の作り方
def harville_disc(p: np.ndarray, g2: float, g3: float) -> np.ndarray:
    return combos.trifecta_from_win(p, g2, g3)


def harville_disc_banded(p: np.ndarray, gam: dict, edges=(0.45, 0.65)) -> np.ndarray:
    """本命の1着確率の高さで3つに分け、帯ごとの割引 (g2, g3) を使う。gam = {0: (g2,g3), 1: ..., 2: ...}。"""
    band = np.digitize(p.max(1) / p.sum(1), edges)
    out = np.empty((p.shape[0], len(combos.PERMS)))
    for b, (g2, g3) in gam.items():
        m = band == b
        if m.any():
            out[m] = combos.trifecta_from_win(p[m], g2, g3)
    return out


