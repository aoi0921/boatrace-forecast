"""実験用（2026-12-22）：展開モデル（LightGBM）を「同じレースで ST だけを変えて何度も」計算するときの速い計算器。

本番の予測からは呼ばない（simulation.py だけが使う）。値は LightGBM の predict と同じ（台本で一致を確かめる）。

考え方（QuickScorer と同じ）：木ごとに葉の集合を64ビットの印で持ち、分岐で右へ行くなら左側の葉の印を、左へ行くなら右側の葉の印を消す。
全ての分岐の印を AND すると、行き先の葉だけが残る。AND の順番は自由なので、
  ST に関係ない列の印はレースに1回だけ計算し、ST の列の印だけを回数ぶん計算して合わせる。
  ST 以外の印を合わせた時点で葉が1枚に決まる木は、回数ぶんの計算から外す。
列ごとに、しきい値を並べた区間の番号 → 木ごとの印（累積の AND）の表を作っておき、表引きだけで済ませる。
前提：1本の木の葉は64枚まで。
"""
from __future__ import annotations

import numpy as np

FULL = np.uint64(0xFFFFFFFFFFFFFFFF)
ONE = np.uint64(1)


class FastTrees:
    def __init__(self, model, n_boat: int, n_static: int):
        """列は [0, n_boat)＝艇ごと、[n_boat, n_static)＝艇×決まり手ごと、[n_static, …)＝ST の列。"""
        d = model.dump_model()
        info = d["tree_info"]
        nt = len(info)
        vals = np.zeros((nt, 64))
        used = np.zeros(nt, np.uint64)                     # 木ごとの、実際にある葉の印
        num, cat = {}, {}
        for k, ti in enumerate(info):
            cnt = [0]

            def walk(nd):
                if "leaf_value" in nd and "split_feature" not in nd:
                    i = cnt[0]
                    cnt[0] += 1
                    vals[k, i] = nd["leaf_value"]
                    return 1 << i
                left = walk(nd["left_child"])
                right = walk(nd["right_child"])
                f, mt = nd["split_feature"], nd["missing_type"]
                keep = (np.uint64(~left & 0xFFFFFFFFFFFFFFFF), np.uint64(~right & 0xFFFFFFFFFFFFFFFF))   # 右へ, 左へ
                if nd["decision_type"] == "==":
                    cat.setdefault(f, []).append((k, {int(x) for x in str(nd["threshold"]).split("||")}, keep))
                else:
                    assert mt in ("None", "NaN"), mt
                    thr = float(nd["threshold"])
                    nan_left = bool(nd["default_left"]) if mt == "NaN" else (0.0 <= thr)
                    num.setdefault(f, []).append((k, thr, keep, nan_left))
                return left | right
            walk(ti["tree_structure"])
            assert cnt[0] <= 64
            used[k] = (1 << cnt[0]) - 1
        st_trees = sorted({k for f, v in num.items() if f >= n_static for k, *_ in v})
        order = st_trees + sorted(set(range(nt)) - set(st_trees))
        self.pos = np.empty(nt, int)
        self.pos[order] = np.arange(nt)
        self.nt, self.ns = nt, len(st_trees)               # 先頭 ns 本が ST の分岐を持つ木
        self.used, self.vals = used[order], vals[order].ravel()
        self.off = (np.arange(nt) * 64).astype(np.int32)
        self.num, self.cat, self.stab = {}, {}, {}
        for f, v in num.items():
            thr = np.unique([x[1] for x in v])
            tab = np.full((len(thr) + 2, nt), FULL)        # 最後の行は空（NaN）
            for k, t, keep, nan_left in v:
                q = self.pos[k]
                i = np.searchsorted(thr, t) + 1
                tab[i:-1, q] &= keep[0]                    # 値 > しきい値 → 右
                tab[:i, q] &= keep[1]
                tab[-1, q] &= keep[int(nan_left)]
            if f >= n_static:                              # ST の列は、使う木だけを (木, 区間) の形で持つ
                cols = np.unique([self.pos[x[0]] for x in v])
                self.stab[f] = (thr, cols, tab[:, cols].T.copy())
            else:
                self.num[f] = (thr, tab)
        for f, v in cat.items():
            top = max(max(s) for _, s, _ in v)
            tab = np.full((top + 3, nt), FULL)             # 最後の2行：一覧に無い番号・空
            for k, s, keep in v:
                r = np.ones(top + 3, bool)
                r[list(s)] = False
                tab[r, self.pos[k]] &= keep[0]
                tab[~r, self.pos[k]] &= keep[1]
            self.cat[f] = (top, tab)
        self.boat = [f for f in range(n_boat) if f in self.num or f in self.cat]
        self.row = [f for f in range(n_boat, n_static) if f in self.num or f in self.cat]
        self.n_static = n_static

    def _bin(self, f, v):
        nan = np.isnan(v)
        if f in self.num:
            thr, tab = self.num[f]
            b = np.searchsorted(thr, v.astype(np.float64), side="left")
        else:
            top, tab = self.cat[f]
            b = np.where(nan | (v < 0) | (v > top), top + 1, np.nan_to_num(v)).astype(int)
        b[nan] = len(tab) - 1
        return tab, b

    def _mask(self, M, feats):
        out = np.tile(self.used, (len(M), 1))
        for f in feats:
            tab, b = self._bin(f, M[:, f])
            out &= tab[b]
        return out

    def _leaf(self, m, off):
        """印のいちばん左の葉の値。"""
        low = np.negative(m)
        low &= m
        low -= ONE
        i = np.bitwise_count(low).astype(np.int32)
        i += off
        return self.vals.take(i)

    def race(self, M, b, F):
        """1レース。M：ST 以外の行（艇×決まり手、行は艇の順）、b：行の艇、F (回数,6,ST の列数)：艇の位置ごとの ST の列。
        戻り値 (行, 回数) の点数。"""
        N = len(F)
        boats, first = np.unique(b, return_index=True)
        base = self._mask(M[first], self.boat)[np.searchsorted(boats, b)] & self._mask(M, self.row)      # (行, 木)
        moves = (base & (base - ONE)) != 0                  # 残る葉が2枚以上＝ST で行き先が変わる木
        fixed = np.where(moves, 0.0, self._leaf(base, self.off)).sum(1)
        out = np.empty((len(M), N))
        for bt in boats:
            rows = np.flatnonzero(b == bt)
            sm = np.full((self.ns, N), FULL)                # (木, 回数)
            for f, (thr, cols, tab) in self.stab.items():
                ix = np.searchsorted(thr, F[:, bt, f - self.n_static].astype(np.float64), side="left")
                ix[np.isnan(F[:, bt, f - self.n_static])] = tab.shape[1] - 1
                sm[cols] &= tab.take(ix, axis=1)
            for j in rows:
                w = np.flatnonzero(moves[j])
                m = sm[w]
                m &= base[j, w, None]
                out[j] = fixed[j] + self._leaf(m, self.off[w, None]).sum(0)
        return out
