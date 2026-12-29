"""実験（2026-12-26）順位付けの学習：評価（比べ方は models/experiments/rank/plan.md）。

  scripts/experiment_rank_eval.py select … 設定期間（2025-06-16〜2025-12-14）だけで主な案を選ぶ（select.json）
  scripts/experiment_rank_eval.py        … 開発期間の比較（report.md・summary.json・pred_*.pkl）
差は同じレースどうしの対で、日単位ブートストラップの95%区間（関数は experiment_oriten_eval.py と共通）。
"""
import json
import sys

import numpy as np

import experiment_multistage as E
import experiment_oriten as O
import experiment_oriten_eval as V
import experiment_rank as R
from boatrace import combos, evaluation as EV

S = R.SEEDS
CANDS = ("R", "RL", "M")


def rd(name):
    return json.loads((R.OUT / name).read_text(encoding="utf-8"))


def base(which, kind):
    out = {}
    for s in S:
        a, b = (O.load(E.OUT / f"res{k}_s{s}.pkl") for k in "AB")
        t = "tri_inner" if which == "inner" else "tri"
        out[s] = np.asarray(a[t], np.float32) if kind == "A" else O.mix(a[t], b[t], R.W).astype(np.float32)
    return out


def pred(tag, which):
    """案の3連単（種→配列）。並びは resA の ids_inner／ids と同じ。"""
    if tag in ("A", "D"):
        return base(which, tag)
    if tag == "M":
        m, D = rd("m.json"), base(which, "D")
        return {s: O.mix(O.load(R.OUT / f"resM{m['kind']}_{which}_s{s}.pkl")["tri"], D[s], m["m"][str(s)]).astype(np.float32) for s in S}
    n = rd("n.json")["N"]
    return {s: O.load(R.OUT / f"res{tag}{n}_{which}_s{s}.pkl")["tri"] for s in S}


def info(which):
    T = O.load(R.WORK / "table.pkl")
    ids = O.load(E.OUT / "resA_s42.pkl")["ids_inner" if which == "inner" else "ids"]
    row = {r: n for n, r in enumerate(T["ids"])}
    return T, np.array([row[r] for r in ids])


def select() -> None:
    T, ix = info("inner")
    y, day = T["y"][ix], T["day"][ix]
    assert day.min() >= "2025-06-16" and day.max() <= "2025-12-14"
    ok = y >= 0
    D = [EV.per_race(x, y) for x in pred("D", "inner").values()]
    out = {"period": [day.min(), day.max()], "n": int(ok.sum()), "N": rd("n.json"), "M": rd("m.json"), "plans": {}}
    for t in CANDS + ("RC",):
        P = [EV.per_race(x, y) for x in pred(t, "inner").values()]
        r = {}
        for k in ("logloss", "top1", "top3", "top10"):
            a, b = (np.mean([q[k] for q in z], 0) for z in (D, P))
            r[k] = {"none": float(a.mean()), "with": float(b.mean()), **V.paired(a, b, day[ok]),
                    "per_seed": [float((q[k] - z[k]).mean()) for z, q in zip(D, P)]}
        out["plans"][t] = r
        print(t, "｜".join(f"{k} {V.f(r[k], k)}" for k in r), "種ごとの予測1位", [round(x * 100, 2) for x in r["top1"]["per_seed"]])
    good = [t for t in CANDS if out["plans"][t]["logloss"]["diff"] <= 0]
    best = max(good, key=lambda t: out["plans"][t]["top1"]["with"]) if good else None
    out["main"] = best if best and out["plans"][best]["top1"]["diff"] > 0 else None
    print("D：", {k: round(float(np.mean([q[k].mean() for q in D])), 5) for k in ("logloss", "top1", "top3", "top10")}, "主な案:", out["main"])
    (R.OUT / "select.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def judge(r) -> str:
    t, l = r["top1"], r["logloss"]
    if t["lo"] > 0 and min(t["per_seed"]) > 0 and l["lo"] <= 0:
        return "効果あり"
    return "効果なし" if t["lo"] <= 0 <= t["hi"] and t["hi"] < 0.002 else "判断できない"


def main() -> None:
    sel = rd("select.json")
    T, dv = info("dev")
    _, iv = info("inner")
    order, days, ven = T["order"][dv], T["day"][dv], T["venue"][dv].astype(int)
    grade = np.array(["不明" if g != g or g in ("nan", "None") else str(g) for g in T["grade"][dv]])
    y = {bt: EV.truth_index(order, bt) for bt in V.BTS}
    yi = {bt: EV.truth_index(T["order"][iv], bt) for bt in V.BTS}
    crs = T["X"][dv, :, 0]
    wc = np.where(order[:, 0] > 0, crs[np.arange(len(dv)), np.maximum(order[:, 0] - 1, 0)], 0).astype(int)
    mainp = sel["main"]
    L, J = [], {"select": sel, "judge": {}, "compare": {}, "groups": {}}
    p = L.append
    p("# 実験：順位付けの学習（1〜3着の並び全体）")
    p(f"\n- 学習 {E.A_START}〜{E.A_END}、設定 {E.INNER_START}〜{E.A_END}、開発 {E.V_START}〜{E.T_END}（{len(dv):,}レース、全24場）。種 {S} の平均")
    p(f"- 上位N組：N={sel['N']['N']}。M：{sel['M']['kind']}、混ぜる重み {sel['M']['m']}。設定期間で選んだ主な案：{mainp or '無し（どれも D の予測1位を上回らない）'}")
    p("- 差は同じレースどうし、日単位ブートストラップ2000回の95%区間。＊＝0をまたがない。対数損失・Brier・ECE は負が良い。ECE の区間は種42")
    p("\n## 設定期間（選ぶのに使った数字。上乗せの本数・温度・重みも同じ期間で決めているので、良く出やすい）")
    p("| 案−D | 対数損失 | 予測1位 | 上位3組 | 上位10組 |\n|---|---|---|---|---|")
    for t, r in sel["plans"].items():
        p(f"| {t} | " + " | ".join(V.f(r[k], k) for k in ("logloss", "top1", "top3", "top10")) + " |")
    comps = [(t, "D") for t in CANDS + ("RC",)] + [("R", "RC"), ("D", "A")] + [(t, "A") for t in CANDS]
    cols = V.KEYS + ["ece", "first", "rec"]
    keep = {}
    for t, b in comps:
        r, prs = V.compare(pred(b, "full"), pred(t, "full"), pred(b, "inner"), pred(t, "inner"), y, yi, order, days)
        lab = f"{t}−{b}"
        J["compare"][lab] = r
        keep[b], keep[t] = prs["sanrentan"]
        print(lab, flush=True)
        if b == "D":
            J["judge"][t] = judge(r["sanrentan"])
        for bt, ja in V.BTS.items():
            q = r[bt]
            p(f"\n### {lab}{'【主】' if (t, b) == (mainp, 'D') else ''}／{ja}（{q['n']:,}レース）")
            p(f"| 指標 | {b} | {t} | 差 [95%区間] | 種ごとの差 |\n|---|---|---|---|---|")
            for k in [c for c in cols if c in q]:
                pc = k in V.PCT and k != "ece"
                g = (lambda x: f"{x:.2%}") if pc else (lambda x: f"{x:.5f}" if k == "ece" else f"{x:.4f}")  # noqa: B023
                ps = "／".join(f"{x * (100 if pc else 1):+.{2 if pc else 4}f}" for x in q[k].get("per_seed", []))
                ex = f"（割合 {q['rec']['share_none']:.1%}→{q['rec']['share_with']:.1%}）" if k == "rec" else ""
                p(f"| {k}{ex} | {g(q[k]['none'])} | {g(q[k]['with'])} | {V.f(q[k], k)} | {ps} |")
    p("\n## 判定（plan.md の条件。D との比較）")
    p("、".join(f"{t}：{v}" for t, v in J["judge"].items()) + "（RC は対照）")
    # 予測1位が入れ替わったレース
    ok = y["sanrentan"] >= 0
    p("\n## 予測1位の組が D から変わったレース（種の平均）\n| 案 | 変わった割合 | そのレースでの的中 D→案 |\n|---|---|---|")
    D = pred("D", "full")
    for t in CANDS + ("RC",):
        P, v = pred(t, "full"), []
        for s in S:
            a, b = D[s].argmax(1)[ok], P[s].argmax(1)[ok]
            c, yy = a != b, y["sanrentan"][ok]
            v.append((c.mean(), (a == yy)[c].mean() if c.any() else 0, (b == yy)[c].mean() if c.any() else 0))
        v = np.mean(v, 0)
        J.setdefault("changed", {})[t] = v.tolist()
        p(f"| {t} | {v[0]:.1%} | {v[1]:.2%} → {v[2]:.2%} |")
    d, ve, gr, w = days[ok], ven[ok], grade[ok], wc[ok]
    G = [(f"3か月：{a}〜{b}", (d >= a) & (d <= b)) for a, b in V.QUARTERS]
    G += [(f"場{v:02d}", ve == v) for v in range(1, 25)]
    G += [(f"1着の展示コース：{c}", w == c) for c in range(1, 7)] + [(f"グレード：{g}", gr == g) for g in np.unique(gr)]
    for t in CANDS + ("RC",):
        p(f"\n## 内訳（3連単）：{t}−D")
        p("| 区分 | レース | 予測1位 D | 予測1位の差 | 対数損失の差 | 上位10組の差 |\n|---|---|---|---|---|---|")
        J["groups"][t] = {}
        for g, m in G:
            x = {k: V.paired(keep["D"][k][m], keep[t][k][m], d[m]) for k in ("top1", "logloss", "top10")}
            J["groups"][t][g] = {"n": int(m.sum()), **x}
            p(f"| {g} | {m.sum():,} | {keep['D']['top1'][m].mean():.2%} | " + " | ".join(V.f(x[k], k) for k in x) + " |")
    p("\n## 効いた特徴量（寄与＝gain の割合、種42）")
    n = sel["N"]["N"]
    for t in ("R", "RL", "RC"):
        im = O.load(R.OUT / f"res{t}{n}_full_s42.pkl")["importance"]
        im = (im / im.sum()).sort_values(ascending=False)
        J.setdefault("importance", {})[t] = im.to_dict()
        p(f"- {t}：確率の列の合計 {im[[c for c in im.index if c in R.RK.PROB]].sum():.1%}。" + "、".join(f"{k} {v:.1%}" for k, v in im.head(12).items()))
    (R.OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (R.OUT / "summary.json").write_text(json.dumps(J, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    ids = T["ids"][dv]
    for t in ("A", "D") + CANDS + ("RC",):
        P = pred(t, "full")
        O.dump({"ids": ids, "race_date": days, "venue": ven, "seeds": list(S), "tri": np.stack([P[s] for s in S]).astype(np.float32),
                "labels": list(combos.PERM_LABELS), "truth_index": y["sanrentan"]}, R.OUT / f"pred_{t}.pkl")
    print("判定", J["judge"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    O.low_priority()
    select() if sys.argv[1:] == ["select"] else main()
