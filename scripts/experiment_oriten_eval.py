"""実験（2026-12-26）オリジナル展示データ：評価。

  scripts/experiment_oriten_eval.py select   … 設定期間（2025-06-16〜2025-12-14）だけで主な案を選ぶ（select.json）
  scripts/experiment_oriten_eval.py          … 開発期間の比較（select.json の案を主にして report.md・summary.json）
主な評価は大村を除く3場（大村は締切前に公開されていない疑い。plan.md の変更）。4場計・大村だけは参考。A＝今の本番の作り方、D＝A と B の対数の混合 0.45:0.55。差は同じレースどうしの対で日単位ブートストラップ。
"""
import json
import sys

import numpy as np
import pandas as pd

import experiment_oriten as O
import experiment_multistage as E
from boatrace import combos, evaluation as EV, multistage as MS, oriten
from experiment_multistage_eval import QUARTERS, SHARE, all_types, mix

SEEDS = O.SEEDS
W = 0.45
BTS = {"sanrentan": "3連単", "sanrenpuku": "3連複", "nirenpuku": "2連複"}
KEYS = ["logloss", "top1", "top3", "top10", "mrr", "brier"]
PCT = {"top1", "top3", "top10", "first", "ece", "rec"}
MAIN_V = (4, 7, 15)
VN = {4: "平和島", 7: "蒲郡", 15: "丸亀", 24: "大村"}
PI = np.array([p[0] for p in combos.PERMS])


def meta():
    df = pd.read_pickle(E.FEAT_PKL)[["race_id", "race_date", "course", "venue_code", "res_rank", "res_technique"]]
    win, tech, order, _ = MS.labels(df, df["res_technique"])
    n = len(df) // 6
    course = df["course"].to_numpy(int).reshape(n, 6)
    ot = O.load(O.WORK / "ot.pkl")
    full = ~np.isnan(ot["X"]).any((1, 2))
    return {"ids": df["race_id"].to_numpy()[::6], "day": df["race_date"].to_numpy()[::6],
            "venue": pd.to_numeric(df["venue_code"].astype(str)).to_numpy(int)[::6], "order": order, "has": ot["has"], "full": full,
            "wc": np.where(order[:, 0] > 0, course[np.arange(n), np.maximum(order[:, 0] - 1, 0)], 0)}


def align(M, res, ix, inner=False):
    """res の3連単を、ix のレースの並びにそろえる。"""
    ids = res["ids_inner"] if inner and "ids_inner" in res else res["ids"]
    tri = res["tri_inner"] if inner and "tri_inner" in res else res["tri"]
    row = {r: n for n, r in enumerate(ids)}
    return np.asarray(tri[[row[r] for r in M["ids"][ix]]], float)


def boot(num, den, days, nb=2000, seed=0):
    """Σnum/Σden の差などを日単位で作り直す。num・den は (レース, 2)＝[なし, あり]。戻り値 (差, 下, 上)。"""
    u, inv = np.unique(days, return_inverse=True)
    N = np.stack([np.bincount(inv, num[:, k], len(u)) for k in (0, 1)], 1)
    D = np.stack([np.bincount(inv, den[:, k], len(u)) for k in (0, 1)], 1)
    w = np.random.default_rng(seed).multinomial(len(u), np.ones(len(u)) / len(u), nb).astype(float)
    r = (w @ N) / np.maximum(w @ D, 1e-12)
    p = N.sum(0) / D.sum(0)
    lo, hi = np.percentile(r[:, 1] - r[:, 0], [2.5, 97.5])
    return {"diff": float(p[1] - p[0]), "lo": float(lo), "hi": float(hi)}


def paired(a, b, days, **k):
    one = np.ones((len(a), 2))
    return boot(np.stack([a, b], 1).astype(float), one, days, **k)


def ece_day(prob, y, days):
    """ECE を日ごとの合計で持つ（ブートストラップ用）。戻り値 (日×区間) の Σ予測・Σ当たり。"""
    ok = y >= 0
    p, u = prob[ok], np.unique(days[ok], return_inverse=True)
    b = np.clip(np.digitize(p, EV.RELIABILITY_BINS) - 1, 0, len(EV.RELIABILITY_BINS) - 2)
    nb = len(EV.RELIABILITY_BINS) - 1
    key = u[1][:, None] * nb + b
    hit = np.zeros_like(p)
    hit[np.arange(len(p)), y[ok]] = 1
    f = lambda w: np.bincount(key.ravel(), w, len(u[0]) * nb).reshape(-1, nb)  # noqa: E731
    return f(p.ravel()), f(hit.ravel()), f(np.ones(p.size))


def ece_boot(pa, pb, y, days, nb=1000):
    A, B = ece_day(pa, y, days), ece_day(pb, y, days)
    w = np.random.default_rng(0).multinomial(len(A[0]), np.ones(len(A[0])) / len(A[0]), nb).astype(float)
    e = lambda S, w: np.abs(w @ S[1] - w @ S[0]).sum(-1) / (w @ S[2]).sum(-1)  # noqa: E731
    one = np.ones((1, len(A[0])))
    d = e(B, w) - e(A, w)
    return {"none": float(e(A, one)[0]), "with": float(e(B, one)[0]), "diff": float((e(B, one) - e(A, one))[0]),
            "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}


def first_hit(tri, order):
    w = np.zeros((len(tri), 6))
    np.add.at(w.T, PI, tri.T)
    return (w.argmax(1) == order[:, 0] - 1).astype(float)


def f(d, k):
    s, u, m = (100, "pt", ".2f") if k in PCT else (1, "", ".4f")
    if k == "ece":
        s, u, m = 1, "", ".5f"
    sig = "＊" if d["lo"] > 0 or d["hi"] < 0 else ""
    return f"{d['diff'] * s:+{m}}{u} [{d['lo'] * s:+{m}}, {d['hi'] * s:+{m}}]{sig}"


def compare(none, wth, none_in, with_in, y, yi, order, days):
    """種ごとの3連単（辞書 種→配列）2組を比べる。none_in・with_in は推奨のしきい値を決める設定期間の予測。"""
    out, prs = {}, {}
    seeds = list(none)
    for bt in BTS:
        ok = y[bt] >= 0
        P = {0: [], 1: []}
        rec = {0: [np.zeros(ok.sum()), np.zeros(ok.sum())], 1: [np.zeros(ok.sum()), np.zeros(ok.sum())]}
        eces = []
        for s in seeds:
            pp = [all_types(x[s])[bt] for x in (none, wth)]
            pi = [all_types(x[s])[bt] for x in (none_in, with_in)]
            for q in (0, 1):
                P[q].append(EV.per_race(pp[q], y[bt]))
                sel = (pp[q].max(1) >= np.quantile(pi[q].max(1), 1 - SHARE))[ok]
                rec[q][0] += sel * (pp[q].argmax(1) == y[bt])[ok]
                rec[q][1] += sel
            eces.append(ece_boot(pp[0], pp[1], y[bt], days))
        m = [{k: np.mean([x[k] for x in P[q]], 0) for k in KEYS} for q in (0, 1)]
        r = {}
        for k in KEYS:
            r[k] = {"none": float(m[0][k].mean()), "with": float(m[1][k].mean()), **paired(m[0][k], m[1][k], days[ok]),
                    "per_seed": [float((P[1][n][k] - P[0][n][k]).mean()) for n in range(len(seeds))]}
        r["ece"] = {k: float(np.mean([e[k] for e in eces])) for k in ("none", "with", "diff")}
        r["ece"].update(lo=eces[0]["lo"], hi=eces[0]["hi"], per_seed=[e["diff"] for e in eces], ci_note="区間は最初の種")
        r["rec"] = {"none": float(rec[0][0].sum() / rec[0][1].sum()), "with": float(rec[1][0].sum() / rec[1][1].sum()),
                    "share_none": float(rec[0][1].sum() / ok.sum() / len(seeds)), "share_with": float(rec[1][1].sum() / ok.sum() / len(seeds)),
                    **boot(np.stack([rec[0][0], rec[1][0]], 1), np.stack([rec[0][1], rec[1][1]], 1), days[ok])}
        if bt == "sanrentan":
            fh = [np.mean([first_hit(x[s], order) for s in seeds], 0)[ok] for x in (none, wth)]
            r["first"] = {"none": float(fh[0].mean()), "with": float(fh[1].mean()), **paired(fh[0], fh[1], days[ok])}
            m[0]["first"], m[1]["first"] = fh
        r["n"] = int(ok.sum())
        out[bt], prs[bt] = r, m
    return out, prs


def res(name):
    return O.load(O.OUT / f"{name}.pkl")


def select() -> None:
    M = meta()
    ix = np.flatnonzero((M["day"] >= E.INNER_START.isoformat()) & (M["day"] <= E.A_END.isoformat()) & np.isin(M["venue"], MAIN_V))
    y = EV.truth_index(M["order"][ix], "sanrentan")
    ok = y >= 0
    days = M["day"][ix][ok]
    none = {s: align(M, O.load(E.OUT / f"resA_s{s}.pkl"), ix, True) for s in SEEDS}
    out = {"n": int(ok.sum()), "venues": MAIN_V, "period": [E.INNER_START.isoformat(), E.A_END.isoformat()]}
    for c in (1, 2):
        w = {s: align(M, res(f"res{c}_ot_inner_s{s}"), ix) for s in SEEDS}
        a, b = ([EV.per_race(x[s], y) for s in SEEDS] for x in (none, w))
        r = {}
        for k in ("logloss", "top1", "top10"):
            am, bm = np.mean([p[k] for p in a], 0), np.mean([p[k] for p in b], 0)
            r[k] = {"none": float(am.mean()), "with": float(bm.mean()), **paired(am, bm, days),
                    "per_seed": [float((q[k] - p[k]).mean()) for p, q in zip(a, b)]}
            print(f"案{c} {k}: なし {am.mean():.4f} あり {bm.mean():.4f} 差 {f(r[k], k)} 種ごと {r[k]['per_seed']}")
        r["iters"] = [res(f"res{c}_ot_inner_s{s}")["iters"] for s in SEEDS]
        out[f"plan{c}"] = r
    out["main"] = 1 if out["plan1"]["logloss"]["diff"] <= out["plan2"]["logloss"]["diff"] else 2
    print("主な案:", out["main"], "レース", out["n"])
    (O.OUT / "select.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    O.low_priority()
    if sys.argv[1:] == ["select"]:
        select()
    else:
        import experiment_oriten_report as R
        R.main()
