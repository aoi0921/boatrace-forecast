"""実験（2026-12-21）多段モデル：評価（A・B・D を src/boatrace/evaluation.py で比べる）。

D：A と B の3連単の確率を対数で重み付けして混ぜ、合計1に割り直したもの。
   log P_D = w log P_A + (1−w) log P_B（+定数）。w は種ごとに、学習期間の最後の182日（内側の予測）の3連単の対数損失で決める。
推奨：券種ごと・案ごと・種ごとに、内側の予測で推奨が15%になるしきい値を決め、開発期間に当てはめる。
実行: .venv/Scripts/python.exe scripts/experiment_multistage_eval.py
出力: models/experiments/multistage/report.md・summary.json
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from boatrace import combos, evaluation as EV, multistage as MS, stage  # noqa: E402
import experiment_multistage as E  # noqa: E402

SEEDS = (42, 1, 2)
BTS = {"sanrentan": "3連単", "sanrenpuku": "3連複", "nirenpuku": "2連複"}
W_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
SHARE = 0.15
QUARTERS = [("2025-12-15", "2026-03-14"), ("2026-03-15", "2026-06-14"), ("2026-06-15", "2026-09-14"),
            ("2026-09-15", "2026-12-14")]


def mix(ta, tb, w):
    z = w * np.log(np.clip(ta, 1e-12, None)) + (1 - w) * np.log(np.clip(tb, 1e-12, None))
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def all_types(tri):
    tri = np.asarray(tri, float)
    return {"sanrentan": tri, "sanrenpuku": combos.trio_from_trifecta(tri), "nirenpuku": stage.pair_from_tri(tri)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    df = pd.read_pickle(E.FEAT_PKL)[["race_id", "race_date", "course", "venue_code", "grade", "res_rank", "res_technique"]]
    n = len(df) // 6
    win, tech, order, _ = MS.labels(df, df["res_technique"])
    ids = df["race_id"].to_numpy()[::6]
    dates = df["race_date"].to_numpy()[::6]
    venue = pd.to_numeric(df["venue_code"].astype(str)).to_numpy(int)[::6]
    grade = df["grade"].astype(str).to_numpy()[::6]
    course = df["course"].to_numpy(int).reshape(n, 6)
    sp = E.split(df)
    dv, iv = sp["dev"], sp["inner_va"]
    y = {bt: EV.truth_index(order[dv], bt) for bt in BTS}
    yi = {bt: EV.truth_index(order[iv], bt) for bt in BTS}
    days = dates[dv]
    wcourse = np.where(win[dv] >= 0, course[dv, np.maximum(win[dv], 0)], 0)
    tlab = np.array([MS.TECH_JA[t] if t >= 0 else "不明" for t in tech[dv]])
    quarter = np.array([next((f"{a}〜{b}" for a, b in QUARTERS if a <= d <= b), "?") for d in days])

    res, summ, prs, recs, wsel, rel = {}, {}, {}, {}, {}, {}
    for s in SEEDS:
        A = pickle.load(open(E.OUT / f"resA_s{s}.pkl", "rb"))
        B = pickle.load(open(E.OUT / f"resB_s{s}.pkl", "rb"))
        assert (A["ids"] == ids[dv]).all() and (B["ids"] == ids[dv]).all()
        assert (A["ids_inner"] == ids[iv]).all() and (B["ids_inner"] == ids[iv]).all()
        ll = {w: EV.summarize(mix(A["tri_inner"], B["tri_inner"], w), yi["sanrentan"])["logloss"] for w in W_GRID}
        w = min(ll, key=ll.get)
        wsel[s] = {"w_A": float(w), "inner_logloss": {str(k): v for k, v in ll.items()}}
        tris = {"A": np.asarray(A["tri"], float), "B": np.asarray(B["tri"], float), "D": mix(A["tri"], B["tri"], w)}
        inner = {"A": A["tri_inner"], "B": B["tri_inner"], "D": mix(A["tri_inner"], B["tri_inner"], w)}
        res[s] = {"A": A, "B": B}
        for m, tri in tris.items():
            pt = all_types(tri)
            pti = all_types(inner[m])
            for bt in BTS:
                summ[s, m, bt] = EV.summarize(pt[bt], y[bt], order[dv] if bt == "sanrentan" else None)
                prs[s, m, bt] = EV.per_race(pt[bt], y[bt])
                th = float(np.quantile(pti[bt].max(1), 1 - SHARE))
                sel = pt[bt].max(1) >= th
                ok = y[bt] >= 0
                hit = (pt[bt].argmax(1) == y[bt])
                recs[s, m, bt] = {"th": th, "share": float(sel[ok].mean()), "hit": float(hit[sel & ok].mean()),
                                  "n": int((sel & ok).sum())}
            if s == 42:
                rel[m] = EV.reliability(pt["sanrentan"], y["sanrentan"])
        print(f"種{s} 完了 w_A={w}", flush=True)

    L = []
    p = L.append
    p("# 実験：決まり手を中間の目標にした多段モデル（案B）と組み合わせ（案D）の比較")
    p("")
    p(f"- 学習 {E.A_START}〜{E.A_END}（設定は最後の182日 {E.INNER_START}〜で決定）／開発 {E.V_START}〜{E.T_END}（{len(dv):,}レース）")
    p("- A：今の本番の作り方（1着モデル＋段階型 stage2・stage3、85列）。B：③1着×決まり手 → ④2着 → ⑤3着。"
      "D：log P = w·log P_A + (1−w)·log P_B を合計1に割り直し（w は種ごとに設定の半年で決定）")
    p(f"- D の重み w（A の重み）：{ {s: wsel[s]['w_A'] for s in SEEDS} }")
    p("- 指標は src/boatrace/evaluation.py。数字は乱数の種 42・1・2 の平均（かっこ内は種ごとの最小〜最大）")
    p("")
    keys = ["top1", "top3", "top10", "logloss", "brier", "mrr", "ece"]
    for bt, ja in BTS.items():
        p(f"## {ja}")
        extra = ["first", "second", "third"] if bt == "sanrentan" else []
        p("| 案 | " + " | ".join(keys + extra) + " | 推奨の割合 | 推奨の的中 |")
        p("|---|" + "---|" * (len(keys) + len(extra) + 2))
        for m in ("A", "B", "D"):
            cells = []
            for k_ in keys + extra:
                v = [summ[s, m, bt][k_] for s in SEEDS]
                pct = k_ in ("top1", "top3", "top10", "first", "second", "third")
                f = (lambda x: f"{x * 100:.2f}%") if pct else (lambda x: f"{x:.4f}")
                cells.append(f"{f(np.mean(v))}<br>({f(min(v))}〜{f(max(v))})")
            r = [recs[s, m, bt] for s in SEEDS]
            cells.append(f"{np.mean([x['share'] for x in r]) * 100:.1f}%")
            cells.append(f"{np.mean([x['hit'] for x in r]) * 100:.2f}%")
            p(f"| {m} | " + " | ".join(cells) + " |")
        p("")
        p(f"### {ja}：差と日単位ブートストラップの95%区間（種の平均のレースごとの値で計算。対数損失・brier は負＝良い）")
        p("| 比較 | " + " | ".join(EV.PER_RACE) + " | 種ごとの top1 の差 |")
        p("|---|" + "---|" * (len(EV.PER_RACE) + 1))
        for m in ("B", "D"):
            a = {k_: np.mean([prs[s, "A", bt][k_] for s in SEEDS], 0) for k_ in EV.PER_RACE}
            b = {k_: np.mean([prs[s, m, bt][k_] for s in SEEDS], 0) for k_ in EV.PER_RACE}
            bd = EV.bootstrap_diff(a, b, days[y[bt] >= 0])
            summ["boot", m, bt] = bd
            cells = []
            for k_ in EV.PER_RACE:
                sc = 100 if k_ in ("top1", "top3", "top10") else 1
                u = "pt" if sc == 100 else ""
                fm = ".2f" if sc == 100 else ".4f"
                sig = "＊" if bd[k_]["lo"] > 0 or bd[k_]["hi"] < 0 else ""
                cells.append(f"{bd[k_]['diff'] * sc:+{fm}}{u}<br>[{bd[k_]['lo'] * sc:+{fm}}, {bd[k_]['hi'] * sc:+{fm}}]{sig}")
            per = ", ".join(f"{(summ[s, m, bt]['top1'] - summ[s, 'A', bt]['top1']) * 100:+.2f}" for s in SEEDS)
            p(f"| {m}−A | " + " | ".join(cells) + f" | {per} |")
        p("")
    p("＊＝95%区間が0をまたがない（偶然のぶれより大きい目安）")
    p("")

    # 内訳（3連単、種の平均）
    ok = y["sanrentan"] >= 0
    groups = {"1着の艇の展示コース": wcourse[ok], "決まり手（実際）": tlab[ok], "場": venue[dv][ok], "3か月ごと": quarter[ok], "グレード": grade[dv][ok]}
    pa = {m: {k_: np.mean([prs[s, m, "sanrentan"][k_] for s in SEEDS], 0) for k_ in EV.PER_RACE} for m in ("A", "B", "D")}
    # 1着の当て（レースごと）
    firsts = {}
    for m in ("A", "B", "D"):
        acc = []
        for s in SEEDS:
            A, B = res[s]["A"], res[s]["B"]
            tri = {"A": np.asarray(A["tri"], float), "B": np.asarray(B["tri"], float),
                   "D": mix(A["tri"], B["tri"], wsel[s]["w_A"])}[m]
            wp = np.zeros((len(tri), 6))
            np.add.at(wp.T, np.array([q[0] for q in combos.PERMS]), tri.T)
            acc.append((wp.argmax(1) == win[dv]).astype(float))
        firsts[m] = np.mean(acc, 0)[ok]
    for gname, g in groups.items():
        p(f"## 内訳（3連単）：{gname}")
        p("| 区分 | レース | top1 A | top1 B | top1 D | B−A | D−A | top10 B−A | top10 D−A | 対数損失 B−A | 対数損失 D−A | 1着の当て A | B | D |")
        p("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for v in sorted(set(g), key=lambda x: (str(type(x)), x)):
            mk = g == v
            if mk.sum() < 30:
                continue
            t1 = {m: pa[m]["top1"][mk].mean() for m in pa}
            t10 = {m: pa[m]["top10"][mk].mean() for m in pa}
            lg = {m: pa[m]["logloss"][mk].mean() for m in pa}
            p(f"| {v} | {mk.sum():,} | {t1['A']:.2%} | {t1['B']:.2%} | {t1['D']:.2%} | {(t1['B'] - t1['A']) * 100:+.2f} | "
              f"{(t1['D'] - t1['A']) * 100:+.2f} | {(t10['B'] - t10['A']) * 100:+.2f} | {(t10['D'] - t10['A']) * 100:+.2f} | "
              f"{lg['B'] - lg['A']:+.4f} | {lg['D'] - lg['A']:+.4f} | {firsts['A'][mk].mean():.1%} | "
              f"{firsts['B'][mk].mean():.1%} | {firsts['D'][mk].mean():.1%} |")
        p("")

    # 信頼性（種42、3連単）
    p("## 確率の信頼性（3連単、種42。区間ごとの 実際÷予測）")
    p("| 区間 | 組の数 | A | B | D |")
    p("|---|---|---|---|---|")
    for i, r in enumerate(rel["A"]):
        rb = next((x for x in rel["B"] if x["from"] == r["from"]), None)
        rd = next((x for x in rel["D"] if x["from"] == r["from"]), None)
        f = lambda x: f"{x['ratio']:.3f}" if x and x["ratio"] else "-"  # noqa: E731
        p(f"| {r['from']:.3f}〜{r['to']:.3f} | {r['n']:,} | {f(r)} | {f(rb)} | {f(rd)} |")
    p("")

    # ③ の決まり手の当たり
    p("## 参考：③の決まり手の予測そのものの当たり（開発期間、種の平均）")
    tk = tech[dv]
    okt = (tk >= 0) & (win[dv] >= 0)
    trn = tech[sp["train"]]
    prior = np.bincount(trn[trn >= 0], minlength=5) / (trn >= 0).sum()
    rows = []
    for s in SEEDS:
        pj = res[s]["B"]["pj"].astype(float)
        pt = pj.sum(1)
        pt = pt / pt.sum(1, keepdims=True)
        ll = -np.log(np.clip(pt[okt, tk[okt]], 1e-12, None)).mean()
        acc = (pt[okt].argmax(1) == tk[okt]).mean()
        e = EV.ece(pt[okt], tk[okt])
        jf = pj.reshape(len(pj), -1)
        jy = win[dv] * 5 + tk
        jll = -np.log(np.clip(jf[okt, jy[okt]], 1e-12, None)).mean()
        jacc = (jf[okt].argmax(1) == jy[okt]).mean()
        rows.append((ll, acc, e, jll, jacc))
    r = np.mean(rows, 0)
    base_ll = -np.log(prior[tk[okt]]).mean()
    p(f"- 決まり手5分類：対数損失 {r[0]:.4f}（学習期間の割合で毎回同じ確率を出した場合 {base_ll:.4f}）、"
      f"正解率 {r[1]:.2%}（いつも「逃げ」なら {(tk[okt] == 0).mean():.2%}）、ECE {r[2]:.4f}")
    p(f"- 1着艇×決まり手（30通り）：対数損失 {r[3]:.4f}、正解率 {r[4]:.2%}")
    pt = res[42]["B"]["pj"].astype(float).sum(1)
    p("")
    p("| 決まり手 | 予測の平均（種42） | 実際の割合 |")
    p("|---|---|---|")
    for t in range(5):
        p(f"| {MS.TECH_JA[t]} | {pt[okt, t].mean():.2%} | {(tk[okt] == t).mean():.2%} |")
    p("")
    p("### 決まり手の確率の信頼性（種42、5分類の全ての確率を区間に分けて 実際÷予測）")
    p("| 区間 | 数 | 予測 | 実際 | 実際÷予測 |")
    p("|---|---|---|---|---|")
    for x in EV.reliability(pt[okt] / pt[okt].sum(1, keepdims=True), tk[okt]):
        p(f"| {x['from']:.3f}〜{x['to']:.3f} | {x['n']:,} | {x['pred']:.4f} | {x['actual']:.4f} | "
          f"{x['ratio']:.3f} |" if x["ratio"] else f"| {x['from']:.3f}〜{x['to']:.3f} | {x['n']:,} | - | - | - |")
    p("")

    # 上限の参考：実際の決まり手を与えたときの2着の当て
    p("## 上限の参考（評価には使わない）：実際の1着を与えたときの2着の当て")
    o2 = order[dv, 1] - 1
    ok2 = (win[dv] >= 0) & (o2 >= 0) & (tk >= 0)
    rr = np.flatnonzero(ok2)
    vals = {"A（1着だけ）": [], "B（1着だけ、決まり手は③の確率で混ぜる）": [], "B（実際の決まり手も与える＝上限の参考）": []}
    for s in SEEDS:
        A, B = res[s]["A"], res[s]["B"]
        pa2 = A["p2"][rr, win[dv][rr]]                             # (m,6)
        vals["A（1着だけ）"].append((pa2.argmax(1) == o2[rr]).mean())
        pj = B["pj"][rr, win[dv][rr]].astype(float)                # (m,5)
        pb2 = B["p2"][rr, win[dv][rr]].astype(float)               # (m,6,5)
        mixp = (pb2 * (pj / np.clip(pj.sum(1, keepdims=True), 1e-12, None))[:, None, :]).sum(2)
        vals["B（1着だけ、決まり手は③の確率で混ぜる）"].append((mixp.argmax(1) == o2[rr]).mean())
        up = pb2[np.arange(len(rr)), :, tk[rr]]
        vals["B（実際の決まり手も与える＝上限の参考）"].append((up.argmax(1) == o2[rr]).mean())
    for k_, v in vals.items():
        p(f"- {k_}：{np.mean(v):.2%}")
    p("")

    # 効いた特徴量（種42）
    p("## 効いた特徴量（種42、寄与の割合の上位12）")
    for nm in ("joint", "cond2", "cond3"):
        imp = res[42]["B"]["importance"][nm]
        imp = (imp / imp.sum()).sort_values(ascending=False).head(12)
        p(f"- {nm}：" + "、".join(f"{k_} {v:.1%}" for k_, v in imp.items()))
    p("")

    # 時間
    p("## 時間")
    ndays = len(np.unique(days))
    for m in ("A", "B"):
        sec = np.mean([res[s][m]["pred_seconds_dev"] for s in SEEDS])
        tr = np.mean([res[s][m]["train_seconds"] for s in SEEDS])
        p(f"- {m}：開発期間 {len(dv):,}レースの予測 {sec:.0f}秒（1日あたり平均 {sec / ndays:.2f}秒、{ndays}日）、学習全体 {tr / 60:.1f}分（1つの種）")
    p(f"- B の本数：{ {s: res[s]['B']['iterations'] for s in SEEDS} }")
    p(f"- A の本数：{ {s: res[s]['A']['iterations'] for s in SEEDS} }")
    (E.OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    js = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in summ.items()}
    js["rec"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in recs.items()}
    js["w"] = {str(k): v for k, v in wsel.items()}
    (E.OUT / "summary.json").write_text(json.dumps(js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
