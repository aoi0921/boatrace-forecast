"""実験（2026-12-22）展開シミュレーション：混合の対照。D3（A＋B＋C）の改善が「3つ混ぜたこと自体」の効果でないかを確かめる。
A＋B＋BF（C の代わりに ST を使わない対照）と A＋C を、D3 と同じ手順（重みは学習期間の最後の182日）で作って比べる。
実行: .venv/Scripts/python.exe scripts/experiment_sim_mixctrl.py → models/experiments/sim/mixctrl.json・mixctrl.log
"""
import pickle
import sys

import numpy as np
import pandas as pd

import experiment_sim_eval as V
from boatrace import evaluation as EV, multistage as MS

E, M = V.E, V.M
MIX = {"D": "A B", "D3": "A B C", "ABF": "A B BF", "AC": "A C"}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df = pd.read_pickle(E.FEAT_PKL)[["race_date", "course", "res_rank", "res_technique"]]
    _, _, order, _ = MS.labels(df, df["res_technique"])
    sp, dates = E.split(df), df["race_date"].to_numpy()[::6]
    y, yi = (EV.truth_index(order[sp[k]], "sanrentan") for k in ("dev", "inner_va"))
    prs, ws = {k: [] for k in MIX}, {}
    for s in V.SEEDS:
        R = {m: pickle.load(open((E.OUT if m in "AB" else M.OUT) / f"res{m}_s{s}.pkl", "rb")) for m in ("A", "B", "BF", "C")}
        for k, ms in MIX.items():
            ms = ms.split()
            if len(ms) == 2:                         # 3つ目の重みを0に固定した形で同じ関数を使う
                _, tab = V.weights3([R[ms[0]]["tri_inner"], R[ms[1]]["tri_inner"], R[ms[1]]["tri_inner"]], yi)
                w = min((v, float(q.split("/")[0])) for q, v in tab.items() if float(q.split("/")[2]) == 0)[1]
                w = (w, round(1 - w, 2))
            else:
                w, _ = V.weights3([R[m]["tri_inner"] for m in ms], yi)
            ws[f"{k}|{s}"] = w
            prs[k].append(EV.per_race(V.mix3([R[m]["tri"] for m in ms], w), y))
        print(s, {k: v for k, v in ws.items() if k.endswith(f"|{s}")}, flush=True)
    av = {k: {q: np.mean([x[q] for x in v], 0) for q in EV.PER_RACE} for k, v in prs.items()}
    J = {"weights": ws, "mean": {k: {q: float(v.mean()) for q, v in a.items()} for k, a in av.items()}, "boot": {}}
    d = dates[sp["dev"]][y >= 0]
    for a, b in (("D", "ABF"), ("ABF", "D3"), ("D", "AC"), ("AC", "D3")):
        J["boot"][f"{b}-{a}"] = bd = EV.bootstrap_diff(av[a], av[b], d)
        print(f"{b}−{a}: " + " / ".join(f"{q} {V.cell(bd, q)}" for q in ("top1", "top3", "top10", "logloss")))
    for k in MIX:
        print(k, {q: round(v, 5) for q, v in J["mean"][k].items()})
    M.save_json("mixctrl.json", J)


if __name__ == "__main__":
    main()
