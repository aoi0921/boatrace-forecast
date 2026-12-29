"""実験（2026-12-21）本番STの分布モデル：A・B・D と A+ST・B+ST・D+ST の比較（src/boatrace/evaluation.py）。

A・B は前段階の保存（models/experiments/multistage/resA_s*.pkl・resB_s*.pkl）をそのまま使う。D は前段階と同じ作り方。
A+ST：win だけに足した版（w）と stage にも足した版（a）のうち、学習期間の最後の182日の3連単の対数損失が小さい方（種ごと）。
D+ST：log P = w·log P_{A+ST} + (1−w)·log P_{B+ST}。w は種ごとに学習期間の最後の182日の3連単の対数損失で決める。
推奨：券種・案・種ごとに、内側の予測で推奨が15%になるしきい値を決め、開発期間に当てはめる（前段階と同じ）。
実行: .venv/Scripts/python.exe scripts/experiment_st_eval.py → models/experiments/st/report_eval.md・summary.json
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from boatrace import evaluation as EV, multistage as MS  # noqa: E402
import experiment_multistage as E  # noqa: E402
import experiment_multistage_eval as ME  # noqa: E402
import experiment_st as X  # noqa: E402

SEEDS = ME.SEEDS
BTS = ME.BTS
MODELS = ("A", "B", "D", "A+ST", "B+ST", "D+ST")
PAIRS = (("A", "A+ST"), ("B", "B+ST"), ("D", "D+ST"), ("A", "D+ST"))


def best_w(ta, tb, y):
    ll = {w: EV.summarize(ME.mix(ta, tb, w), y)["logloss"] for w in ME.W_GRID}
    return float(min(ll, key=ll.get))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    df = pd.read_pickle(E.FEAT_PKL)[["race_id", "race_date", "course", "venue_code", "grade", "res_rank", "res_technique"]]
    n = len(df) // 6
    win, tech, order, _ = MS.labels(df, df["res_technique"])
    ids, dates = df["race_id"].to_numpy()[::6], df["race_date"].to_numpy()[::6]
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
    quarter = np.array([next((f"{a}〜{b}" for a, b in ME.QUARTERS if a <= d <= b), "?") for d in days])

    summ, prs, recs, sel, rel, raw = {}, {}, {}, {}, {}, {}
    for s in SEEDS:
        A = pickle.load(open(E.OUT / f"resA_s{s}.pkl", "rb"))
        B = pickle.load(open(E.OUT / f"resB_s{s}.pkl", "rb"))
        AS = pickle.load(open(X.OUT / f"resAST_s{s}.pkl", "rb"))
        BS = pickle.load(open(X.OUT / f"resBST_s{s}.pkl", "rb"))
        for r in (A, B, AS, BS):
            assert (r["ids"] == ids[dv]).all() and (r["ids_inner"] == ids[iv]).all()
        lla = {v: EV.summarize(AS["tri_inner"][v], yi["sanrentan"])["logloss"] for v in ("w", "a")}
        va = min(lla, key=lla.get)
        wD = best_w(A["tri_inner"], B["tri_inner"], yi["sanrentan"])
        wDS = best_w(AS["tri_inner"][va], BS["tri_inner"], yi["sanrentan"])
        sel[s] = {"A+ST_variant": va, "A+ST_inner_logloss": lla, "w_D": wD, "w_D+ST": wDS,
                  "A+ST_dev_logloss_both": {v: EV.summarize(np.asarray(AS["tri"][v], float), y["sanrentan"])["logloss"] for v in ("w", "a")}}
        tris = {"A": A["tri"], "B": B["tri"], "D": ME.mix(A["tri"], B["tri"], wD), "A+ST": AS["tri"][va], "B+ST": BS["tri"],
                "D+ST": ME.mix(AS["tri"][va], BS["tri"], wDS)}
        inner = {"A": A["tri_inner"], "B": B["tri_inner"], "D": ME.mix(A["tri_inner"], B["tri_inner"], wD),
                 "A+ST": AS["tri_inner"][va], "B+ST": BS["tri_inner"], "D+ST": ME.mix(AS["tri_inner"][va], BS["tri_inner"], wDS)}
        raw[s] = {"AS": AS, "BS": BS, "B": B}
        for m in MODELS:
            pt, pti = ME.all_types(tris[m]), ME.all_types(inner[m])
            for bt in BTS:
                summ[s, m, bt] = EV.summarize(pt[bt], y[bt], order[dv] if bt == "sanrentan" else None)
                prs[s, m, bt] = EV.per_race(pt[bt], y[bt])
                th = float(np.quantile(pti[bt].max(1), 1 - ME.SHARE))
                sl = pt[bt].max(1) >= th
                ok = y[bt] >= 0
                hit = pt[bt].argmax(1) == y[bt]
                recs[s, m, bt] = {"th": th, "share": float(sl[ok].mean()), "hit": float(hit[sl & ok].mean())}
            if s == 42:
                rel[m] = EV.reliability(pt["sanrentan"], y["sanrentan"])
        print(f"種{s} 完了 {sel[s]}", flush=True)

    L = []
    p = L.append
    p("# 本番STの分布モデル：A・B・D と A+ST・B+ST・D+ST の比較（開発期間）")
    p("")
    p(f"- 学習 {E.A_START}〜{E.A_END}（設定は最後の182日 {E.INNER_START}〜）／開発 {E.V_START}〜{E.T_END}（{len(dv):,}レース）。種 42・1・2 の平均（かっこ内は最小〜最大）")
    p(f"- A+ST の版（w＝win だけ、a＝stage にも）と D・D+ST の重み w（A 側の重み）：{ {s: (sel[s]['A+ST_variant'], sel[s]['w_D'], sel[s]['w_D+ST']) for s in SEEDS} }")
    p("")
    keys = ["top1", "top3", "top10", "logloss", "brier", "mrr", "ece"]
    for bt, ja in BTS.items():
        p(f"## {ja}")
        extra = ["first", "second", "third"] if bt == "sanrentan" else []
        p("| 案 | " + " | ".join(keys + extra) + " | 推奨の割合 | 推奨の的中 |")
        p("|---|" + "---|" * (len(keys) + len(extra) + 2))
        for m in MODELS:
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
        p(f"### {ja}：差と日単位ブートストラップの95%区間（対数損失・brier は負＝良い。＊＝区間が0をまたがない）")
        p("| 比較 | " + " | ".join(EV.PER_RACE) + " | ECE の差（種42） | 種ごとの top1 の差 |")
        p("|---|" + "---|" * (len(EV.PER_RACE) + 2))
        for a_, b_ in PAIRS:
            a = {k_: np.mean([prs[s, a_, bt][k_] for s in SEEDS], 0) for k_ in EV.PER_RACE}
            b = {k_: np.mean([prs[s, b_, bt][k_] for s in SEEDS], 0) for k_ in EV.PER_RACE}
            bd = EV.bootstrap_diff(a, b, days[y[bt] >= 0])
            summ["boot", f"{b_}-{a_}", bt] = bd
            cells = []
            for k_ in EV.PER_RACE:
                sc = 100 if k_ in ("top1", "top3", "top10") else 1
                u, fm = ("pt", ".2f") if sc == 100 else ("", ".4f")
                sig = "＊" if bd[k_]["lo"] > 0 or bd[k_]["hi"] < 0 else ""
                cells.append(f"{bd[k_]['diff'] * sc:+{fm}}{u}<br>[{bd[k_]['lo'] * sc:+{fm}}, {bd[k_]['hi'] * sc:+{fm}}]{sig}")
            cells.append(f"{summ[42, b_, bt]['ece'] - summ[42, a_, bt]['ece']:+.5f}")
            per = ", ".join(f"{(summ[s, b_, bt]['top1'] - summ[s, a_, bt]['top1']) * 100:+.2f}" for s in SEEDS)
            p(f"| {b_}−{a_} | " + " | ".join(cells) + f" | {per} |")
        p("")

    ok = y["sanrentan"] >= 0
    pa = {m: {k_: np.mean([prs[s, m, "sanrentan"][k_] for s in SEEDS], 0) for k_ in EV.PER_RACE} for m in MODELS}
    groups = {"1着の艇の展示コース": wcourse[ok], "決まり手（実際）": tlab[ok], "場": venue[dv][ok], "3か月ごと": quarter[ok],
              "グレード": grade[dv][ok]}
    for gname, g in groups.items():
        p(f"## 内訳（3連単、種の平均）：{gname}")
        p("| 区分 | レース | top1 D | top1 D+ST | D+ST−D | A+ST−A | B+ST−B | D+ST−A | top10 D+ST−D | 対数損失 D+ST−D | A+ST−A | B+ST−B |")
        p("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for v in sorted(set(g), key=lambda x: (str(type(x)), x)):
            mk = g == v
            if mk.sum() < 30:
                continue
            t1 = {m: pa[m]["top1"][mk].mean() for m in MODELS}
            t10 = {m: pa[m]["top10"][mk].mean() for m in MODELS}
            lg = {m: pa[m]["logloss"][mk].mean() for m in MODELS}
            p(f"| {v} | {mk.sum():,} | {t1['D']:.2%} | {t1['D+ST']:.2%} | {(t1['D+ST'] - t1['D']) * 100:+.2f} | "
              f"{(t1['A+ST'] - t1['A']) * 100:+.2f} | {(t1['B+ST'] - t1['B']) * 100:+.2f} | {(t1['D+ST'] - t1['A']) * 100:+.2f} | "
              f"{(t10['D+ST'] - t10['D']) * 100:+.2f} | {lg['D+ST'] - lg['D']:+.4f} | {lg['A+ST'] - lg['A']:+.4f} | {lg['B+ST'] - lg['B']:+.4f} |")
        p("")

    p("## 確率の信頼性（3連単、種42。区間ごとの 実際÷予測）")
    p("| 区間 | 組の数 | " + " | ".join(MODELS) + " |")
    p("|---|---|" + "---|" * len(MODELS))
    for r in rel["A"]:
        cells = []
        for m in MODELS:
            x = next((z for z in rel[m] if z["from"] == r["from"]), None)
            cells.append(f"{x['ratio']:.3f}" if x and x["ratio"] else "-")
        p(f"| {r['from']:.3f}〜{r['to']:.3f} | {r['n']:,} | " + " | ".join(cells) + " |")
    p("")

    p("## ③ の決まり手の予測の当たり（開発期間、種の平均）")
    tk = tech[dv]
    okt = (tk >= 0) & (win[dv] >= 0)
    for nm, key in (("B", "B"), ("B+ST", "BS")):
        rows = []
        for s in SEEDS:
            pj = raw[s][key]["pj"].astype(float)
            pt = pj.sum(1)
            pt = pt / pt.sum(1, keepdims=True)
            jf = pj.reshape(len(pj), -1)
            jy = win[dv] * 5 + tk
            rows.append((-np.log(np.clip(pt[okt, tk[okt]], 1e-12, None)).mean(), (pt[okt].argmax(1) == tk[okt]).mean(),
                         -np.log(np.clip(jf[okt, jy[okt]], 1e-12, None)).mean()))
        r = np.mean(rows, 0)
        p(f"- {nm}：決まり手5分類の対数損失 {r[0]:.4f}・正解率 {r[1]:.2%}、1着艇×決まり手の対数損失 {r[2]:.4f}")
    p(f"- B+ST の ④ が B と同じに作れたか（開発期間の P(2着|1着,決まり手) の差の最大）：{ {s: raw[s]['BS'].get('same_p2_as_B') for s in SEEDS} }")
    p("")

    p("## 効いた特徴量（種42、gain の割合）")
    for nm, imp in (("A+ST の win", raw[42]["AS"]["importance"]["win"]), ("A+ST の stage2（a 版）", raw[42]["AS"]["importance"]["Sstage2"]),
                    ("B+ST の ③", raw[42]["BS"]["importance"]["joint"])):
        sh = imp / imp.sum()
        sts = sh[[c for c in sh.index if c.startswith("sts_")]].sort_values(ascending=False)
        p(f"- {nm}：ST の13列の合計 {sts.sum():.1%}。上位12：" + "、".join(f"{k_} {v:.1%}" for k_, v in sh.sort_values(ascending=False).head(12).items()))
        p(f"  - ST の列：" + "、".join(f"{k_} {v:.1%}" for k_, v in sts.items()))
    p("")
    p("## 時間（1つの種）")
    ndays = len(np.unique(days))
    p("- 種ごとの値の中央値（実行中にPCが休止した種があり、その種の時間は休止を含むため）")
    for nm, key in (("A+ST", "AS"), ("B+ST", "BS")):
        sec = np.median([raw[s][key]["pred_seconds_dev"] for s in SEEDS])
        tr = np.median([raw[s][key]["train_seconds"] for s in SEEDS])
        p(f"- {nm}：開発期間の予測 {sec:.0f}秒（1日あたり {sec / ndays:.2f}秒）、学習全体 {tr / 60:.1f}分"
          + ("（A+ST は w 版と a 版の stage を両方学習した時間）" if key == "AS" else ""))
    p(f"- A+ST の本数：{ {s: raw[s]['AS']['iterations'] for s in SEEDS} }")
    p(f"- B+ST の本数：{ {s: raw[s]['BS']['iterations'] for s in SEEDS} }")
    (X.OUT / "report_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    js = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in summ.items()}
    js["rec"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in recs.items()}
    js["selection"] = {str(k): v for k, v in sel.items()}
    (X.OUT / "summary.json").write_text(json.dumps(js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
