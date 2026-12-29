"""実験（2026-12-22）展開シミュレーション：前段階（STの要約を特徴量に足した B+ST・D+ST）との直接の比較と、ECE の差のぶれ。
実行: .venv/Scripts/python.exe scripts/experiment_sim_stcmp.py → models/experiments/sim/stcmp.json・stcmp.log
"""
import pickle
import sys

import numpy as np
import pandas as pd

import experiment_sim_eval as V
import experiment_st as X
from boatrace import evaluation as EV, multistage as MS

E, M = V.E, V.M


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df = pd.read_pickle(E.FEAT_PKL)[["race_date", "course", "res_rank", "res_technique"]]
    win, tech, order, _ = MS.labels(df, df["res_technique"])
    sp, dates = E.split(df), df["race_date"].to_numpy()[::6]
    dv = sp["dev"]
    yi = EV.truth_index(order[sp["inner_va"]], "sanrentan")
    y = {bt: EV.truth_index(order[dv], bt) for bt in V.BTS}
    prs, tk, s42 = {}, {"B+ST": [], "C": []}, {}
    for s in V.SEEDS:
        A, B, C = (pickle.load(open(p / f"res{m}_s{s}.pkl", "rb")) for m, p in (("A", E.OUT), ("B", E.OUT), ("C", M.OUT)))
        AS, BS = (pickle.load(open(X.OUT / f"res{m}_s{s}.pkl", "rb")) for m in ("AST", "BST"))
        va = min(("w", "a"), key=lambda v: EV.summarize(AS["tri_inner"][v], yi)["logloss"])      # 前段階と同じ選び方
        wd = min(V.W_GRID, key=lambda w: EV.summarize(V.mix(A["tri_inner"], B["tri_inner"], w), yi)["logloss"])
        ws = min(V.W_GRID, key=lambda w: EV.summarize(V.mix(AS["tri_inner"][va], BS["tri_inner"], w), yi)["logloss"])
        w3, _ = V.weights3([q["tri_inner"] for q in (A, B, C)], yi)
        T = {"A": A["tri"], "B": B["tri"], "C": C["tri"], "B+ST": BS["tri"], "D": V.mix(A["tri"], B["tri"], wd),
             "D+ST": V.mix(AS["tri"][va], BS["tri"], ws), "D3": V.mix3([q["tri"] for q in (A, B, C)], w3)}
        for k, t in T.items():
            prs.setdefault(k, []).append(EV.per_race(t, y["sanrentan"]))
        ok = (tech[dv] >= 0) & (win[dv] >= 0)
        for k, q in (("B+ST", BS), ("C", C)):
            p = q["pj"][ok].astype(float).sum(1)
            tk[k].append(-np.log(p[np.arange(ok.sum()), tech[dv][ok]] / p.sum(1)))
        if s == 42:
            s42 = {k: V.all_types(T[k]) for k in ("A", "B", "C", "D", "D3")}
        print("種", s, "D+ST の版と重み", va, ws, flush=True)
    av = {k: {q: np.mean([x[q] for x in v], 0) for q in EV.PER_RACE} for k, v in prs.items()}
    d, J = dates[dv], {"boot": {}, "ece": {}}
    for a, b in (("B+ST", "C"), ("D+ST", "D3")):
        J["boot"][f"{b}-{a}"] = bd = EV.bootstrap_diff(av[a], av[b], d[y["sanrentan"] >= 0])
        print(f"{b}−{a}: " + " / ".join(f"{q} {V.cell(bd, q)}" for q in ("top1", "top3", "top10", "logloss")))
    x = V.day_boot(np.mean(tk["C"], 0) - np.mean(tk["B+ST"], 0), d[ok])
    J["tech_ll"] = {k: float(np.mean(v)) for k, v in tk.items()} | {"C-B+ST": x}
    print("決まり手5分類の対数損失", J["tech_ll"])
    # ECE の差（種42、日単位200回）
    u, inv = np.unique(d, return_inverse=True)
    rng = np.random.default_rng(0)
    pk = [np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(200)]
    for bt in V.BTS:
        base = {k: EV.ece(v[bt], y[bt]) for k, v in s42.items()}
        bs = {k: [] for k in ("C", "D", "D3")}
        for c in pk:
            r = np.repeat(np.arange(len(d)), c[inv])
            e0 = EV.ece(s42["A"][bt][r], y[bt][r])
            for k in bs:
                bs[k].append(EV.ece(s42[k][bt][r], y[bt][r]) - e0)
        J["ece"][bt] = {k: [base[k] - base["A"], *map(float, np.percentile(v, [2.5, 97.5]))] for k, v in bs.items()}
        print(bt, "ECE", {k: round(v, 5) for k, v in base.items()}, "A との差", {k: [round(z, 5) for z in v] for k, v in J["ece"][bt].items()}, flush=True)
    M.save_json("stcmp.json", J)


if __name__ == "__main__":
    main()
