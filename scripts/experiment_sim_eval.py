"""実験（2026-12-22）展開シミュレーション：評価（A・B・C・D・D3 を src/boatrace/evaluation.py で比べる）。

D ：A＋B の対数の重み付き平均（前段階と同じ。重みは学習期間の最後の182日）。
BF：対照。B の③を、ST を入れずに C と同じレース（フライング・STの無い艇のあるレースを除く）で学習したもの。
D3：A＋B＋C の対数の重み付き平均（重みは 0.05 刻みの全ての組から、学習期間の最後の182日の3連単の対数損失で決める）。
上限の参考：展開モデルに実際の本番STを入れたもの（評価・採用の判断には使わない）。
実行: .venv/Scripts/python.exe scripts/experiment_sim_eval.py → models/experiments/sim/report_eval.md・summary.json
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
from boatrace import combos, evaluation as EV, multistage as MS  # noqa: E402
import experiment_multistage as E  # noqa: E402
import experiment_sim as M  # noqa: E402
from experiment_multistage_eval import BTS, QUARTERS, SEEDS, SHARE, W_GRID, all_types, mix  # noqa: E402

MODELS = ("A", "B", "BF", "C", "D", "D3")
PAIRS = (("A", "C"), ("B", "C"), ("B", "BF"), ("BF", "C"), ("A", "D"), ("A", "D3"), ("D", "D3"))
TK = ("B", "BF", "C")
PCT = ("top1", "top3", "top10", "first", "second", "third")
L, J = [], {}
P_FIRST = np.array([q[0] for q in combos.PERMS])


def p(m=""):
    L.append(m)


def mix3(ts, w):
    z = sum(wi * np.log(np.clip(np.asarray(t, float), 1e-12, None)) for t, wi in zip(ts, w))
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def weights3(ts, y):
    ok = np.flatnonzero(y >= 0)
    lg = [np.log(np.clip(np.asarray(t, float)[ok], 1e-12, None)) for t in ts]
    best, table = None, {}
    for a in W_GRID:
        for b in W_GRID:
            c = round(1 - a - b, 2)
            if c < 0:
                continue
            z = a * lg[0] + b * lg[1] + c * lg[2]
            mx = z.max(1)
            ll = float((mx + np.log(np.exp(z - mx[:, None]).sum(1)) - z[np.arange(len(ok)), y[ok]]).mean())
            table[f"{a}/{b}/{c}"] = ll
            if best is None or ll < best[0]:
                best = (ll, (float(a), float(b), float(c)))
    return best[1], table


def first_hit(tri, win):
    wp = np.zeros((len(tri), 6))
    np.add.at(wp.T, P_FIRST, np.asarray(tri, float).T)
    return (wp.argmax(1) == win).astype(float)


def cell(bd, k):
    sc, u, fm = (100, "pt", ".2f") if k in PCT else (1, "", ".4f")
    x = bd[k]
    s = "＊" if x["lo"] > 0 or x["hi"] < 0 else ""
    return f"{x['diff'] * sc:+{fm}}{u} [{x['lo'] * sc:+{fm}}, {x['hi'] * sc:+{fm}}]{s}"


def bin_ece(pr, hit):
    """1つの出来事の確率の信頼性（区間は evaluation.RELIABILITY_BINS）。"""
    ix = np.clip(np.digitize(pr, EV.RELIABILITY_BINS) - 1, 0, len(EV.RELIABILITY_BINS) - 2)
    n = np.bincount(ix, minlength=14)
    return float(np.abs(np.bincount(ix, pr, 14) - np.bincount(ix, hit, 14)).sum() / n.sum())


def day_boot(d, days, n=1000):
    u, inv = np.unique(days, return_inverse=True)
    s, c = np.bincount(inv, d), np.bincount(inv).astype(float)
    rng = np.random.default_rng(0)
    v = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))
        v.append((s * w).sum() / (c * w).sum())
    return float(d.mean()), *map(float, np.percentile(v, [2.5, 97.5]))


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
    w_, t_ = win[dv], tech[dv]
    summ, prs, recs, wsel, rel, firsts, res = {}, {}, {}, {}, {m: [] for m in MODELS}, {m: [] for m in MODELS}, {}
    up = []
    for s in SEEDS:
        R = {m: pickle.load(open(d / f"res{m}_s{s}.pkl", "rb")) for m, d in (("A", E.OUT), ("B", E.OUT), ("BF", M.OUT), ("C", M.OUT))}
        for m in R:
            assert (R[m]["ids"] == ids[dv]).all() and (R[m]["ids_inner"] == ids[iv]).all()
        ll = {w: EV.summarize(mix(R["A"]["tri_inner"], R["B"]["tri_inner"], w), yi["sanrentan"])["logloss"] for w in W_GRID}
        w = min(ll, key=ll.get)
        w3, tab = weights3([R[m]["tri_inner"] for m in "ABC"], yi["sanrentan"])
        wsel[s] = {"D_wA": float(w), "D3": w3, "inner_D": ll[w], "inner_D3": min(tab.values()),
                   "inner_A": tab["1.0/0.0/0.0"], "inner_B": tab["0.0/1.0/0.0"], "inner_C": tab["0.0/0.0/1.0"]}
        tr = {m: np.asarray(R[m]["tri"], float) for m in R}
        ti = {m: R[m]["tri_inner"] for m in R}
        tr["D"], ti["D"] = mix(tr["A"], tr["B"], w), mix(ti["A"], ti["B"], w)
        tr["D3"], ti["D3"] = mix3([tr[m] for m in "ABC"], w3), mix3([ti[m] for m in "ABC"], w3)
        for m in MODELS:
            pt, pti = all_types(tr[m]), all_types(ti[m])
            firsts[m].append(first_hit(tr[m], w_))
            for bt in BTS:
                summ[s, m, bt] = EV.summarize(pt[bt], y[bt], order[dv] if bt == "sanrentan" else None)
                prs[s, m, bt] = EV.per_race(pt[bt], y[bt])
                th = float(np.quantile(pti[bt].max(1), 1 - SHARE))
                sel, ok = pt[bt].max(1) >= th, y[bt] >= 0
                recs[s, m, bt] = {"th": th, "share": float(sel[ok].mean()), "hit": float((pt[bt].argmax(1) == y[bt])[sel & ok].mean())}
            rel[m].append(EV.reliability(pt["sanrentan"], y["sanrentan"]))
        # 上限の参考
        oku = (~np.isnan(R["C"]["tri_up"][:, 0])) & (y["sanrentan"] >= 0) & (t_ >= 0)
        q = np.flatnonzero(oku)
        row = {"n": len(q)}
        for nm, tri in (("A", tr["A"]), ("B", tr["B"]), ("C", tr["C"]), ("実際のSTを入れた展開モデル", R["C"]["tri_up"].astype(float))):
            pt = all_types(tri[q])
            v = EV.summarize(pt["sanrentan"], y["sanrentan"][q], order[dv][q])
            v["top1_2t"] = EV.summarize(pt["nirenpuku"], y["nirenpuku"][q])["top1"]
            v["top1_3f"] = EV.summarize(pt["sanrenpuku"], y["sanrenpuku"][q])["top1"]
            row[nm] = v
        for nm, pj in (("B", R["B"]["pj"]), ("C", R["C"]["pj"]), ("実際のSTを入れた展開モデル", R["C"]["pj_up"])):
            pk = pj[q].astype(float).sum(1)
            row[nm]["tech_ll"] = float(-np.log(np.clip(pk[np.arange(len(q)), t_[q]] / pk.sum(1), 1e-12, None)).mean())
            row[nm]["tech_acc"] = float((pk.argmax(1) == t_[q]).mean())
        up.append(row)
        res[s] = {m: {k: v for k, v in R[m].items() if not k.startswith("tri")} for m in R}
        print(f"種{s} 重み D={w} D3={w3}", flush=True)

    p("# 展開シミュレーション（案C）の比較（開発期間）")
    p(f"\n- 学習 {E.A_START}〜{E.A_END}（設定は最後の182日 {E.INNER_START}〜）／開発 {E.V_START}〜{E.T_END}（{len(dv):,}レース）。種 42・1・2 の平均（かっこ内は最小〜最大）")
    p(f"- D の重み（A の側）：{ {s: v['D_wA'] for s, v in wsel.items()} }、D3 の重み（A/B/C）：{ {s: v['D3'] for s, v in wsel.items()} }")
    p("- 学習期間の最後の182日の3連単の対数損失（種ごと）：" + "、".join(
        f"種{s} A {v['inner_A']:.4f}・B {v['inner_B']:.4f}・C {v['inner_C']:.4f}・D {v['inner_D']:.4f}・D3 {v['inner_D3']:.4f}" for s, v in wsel.items()))
    keys = ["top1", "top3", "top10", "logloss", "brier", "mrr", "ece"]
    for bt, ja in BTS.items():
        ex = ["first", "second", "third"] if bt == "sanrentan" else []
        p(f"\n## {ja}\n| 案 | " + " | ".join(keys + ex) + " | 推奨の割合 | 推奨の的中 |")
        p("|---|" + "---|" * (len(keys + ex) + 2))
        for m in MODELS:
            c = []
            for k in keys + ex:
                v = [summ[s, m, bt][k] for s in SEEDS]
                f = (lambda x: f"{x * 100:.2f}%") if k in PCT else (lambda x: f"{x:.4f}" if k != "ece" else f"{x:.5f}")
                c.append(f"{f(np.mean(v))}<br>({f(min(v))}〜{f(max(v))})")
            c += [f"{np.mean([recs[s, m, bt]['share'] for s in SEEDS]) * 100:.1f}%", f"{np.mean([recs[s, m, bt]['hit'] for s in SEEDS]) * 100:.2f}%"]
            p(f"| {m} | " + " | ".join(c) + " |")
        p(f"\n### {ja}：差と日単位ブートストラップの95%区間（対数損失・brier は負＝良い。＊＝0をまたがない）")
        p("| 比較 | " + " | ".join(EV.PER_RACE) + " | 種ごとの top1 の差 |\n|---|" + "---|" * (len(EV.PER_RACE) + 1))
        for a, b in PAIRS:
            va, vb = ({k: np.mean([prs[s, m, bt][k] for s in SEEDS], 0) for k in EV.PER_RACE} for m in (a, b))
            bd = EV.bootstrap_diff(va, vb, days[y[bt] >= 0])
            J[f"boot|{b}-{a}|{bt}"] = bd
            per = ", ".join(f"{(summ[s, b, bt]['top1'] - summ[s, a, bt]['top1']) * 100:+.2f}" for s in SEEDS)
            p(f"| {b}−{a} | " + " | ".join(cell(bd, k) for k in EV.PER_RACE) + f" | {per} |")

    ok = y["sanrentan"] >= 0
    pa = {m: {k: np.mean([prs[s, m, "sanrentan"][k] for s in SEEDS], 0) for k in EV.PER_RACE} for m in MODELS}
    fh = {m: np.mean(firsts[m], 0)[ok] for m in MODELS}
    quarter = np.array([next((f"{a}〜{b}" for a, b in QUARTERS if a <= d <= b), "?") for d in days])
    wc = np.where(w_ >= 0, course[dv, np.maximum(w_, 0)], 0)
    tl = np.array([MS.TECH_JA[t] if t >= 0 else "不明" for t in t_])
    for gn, g in {"1着の艇の展示コース": wc, "決まり手（実際）": tl, "3か月ごと": quarter, "場": venue[dv], "グレード": grade[dv]}.items():
        g = g[ok]
        p(f"\n## 内訳（3連単）：{gn}\n| 区分 | レース | " + " | ".join(f"top1 {m}" for m in MODELS) +
          " | top10 C−B | top10 D3−D | 対数損失 C−A | C−B | C−BF | D3−D | 1着の当て A | B | C | D3 |\n|---|---|" + "---|" * (len(MODELS) + 10))
        J[f"group|{gn}"] = {}
        for v in sorted(set(g), key=lambda x: (str(type(x)), x)):
            k = g == v
            if k.sum() < 30:
                continue
            f = {q: {m: float(pa[m][q][k].mean()) for m in MODELS} for q in ("top1", "top10", "logloss")}
            J[f"group|{gn}"][str(v)] = {"n": int(k.sum()), **f}
            t10, lg = f["top10"], f["logloss"]
            p(f"| {v} | {k.sum():,} | " + " | ".join(f"{f['top1'][m]:.2%}" for m in MODELS) +
              f" | {(t10['C'] - t10['B']) * 100:+.2f} | {(t10['D3'] - t10['D']) * 100:+.2f} | {lg['C'] - lg['A']:+.4f} | {lg['C'] - lg['B']:+.4f} | {lg['C'] - lg['BF']:+.4f} | "
              f"{lg['D3'] - lg['D']:+.4f} | " + " | ".join(f"{fh[m][k].mean():.1%}" for m in ("A", "B", "C", "D3")) + " |")

    p("\n## 確率の信頼性（3連単、種42。区間ごとの 実際÷予測）\n| 区間 | " + " | ".join(MODELS) + " |\n|---|" + "---|" * len(MODELS))
    for r in rel["A"][0]:
        c = [next((f"{x['ratio']:.3f}（{x['n']:,}）" for x in rel[m][0] if x["from"] == r["from"] and x["ratio"]), "-") for m in MODELS]
        p(f"| {r['from']:.3f}〜{r['to']:.3f} | " + " | ".join(c) + " |")

    # 展開の見込み（決まり手の確率）
    okt = np.flatnonzero((t_ >= 0) & (w_ >= 0))
    tk = t_[okt]
    one = np.eye(5)[tk]
    pk = {m: [] for m in TK}
    jt = {m: [] for m in TK}
    for s in SEEDS:
        for m in TK:
            pj = res[s][m]["pj"][okt].astype(float)
            pj /= pj.sum((1, 2), keepdims=True)
            pk[m].append(pj.sum(1))
            jt[m].append(pj)
    p("\n## 展開の見込み（決まり手の確率）の信頼性：B の③、対照 BF、C（シミュレーション）\n| 指標（種の平均） | B | BF | C | 差 C−B | 差 C−BF |\n|---|---|---|---|---|---|")
    r5 = np.arange(len(okt))
    nll = {m: np.mean([-np.log(np.clip(x[r5, tk], 1e-12, None)) for x in pk[m]], 0) for m in TK}
    jll = {m: np.mean([-np.log(np.clip(x[r5, w_[okt], tk], 1e-12, None)) for x in jt[m]], 0) for m in TK}
    for nm, v in (("決まり手5分類の対数損失", nll), ("1着の艇×決まり手の対数損失", jll)):
        d = day_boot(v["C"] - v["B"], days[okt])
        d2 = day_boot(v["C"] - v["BF"], days[okt])
        J[f"tenkai|{nm}"] = {**{m: float(v[m].mean()) for m in TK}, "C-B": d, "C-BF": d2}
        p(f"| {nm} | " + " | ".join(f"{v[m].mean():.4f}" for m in TK) + "".join(f" | {x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]" for x in (d, d2)) + " |")
    acc = {m: np.mean([(x.argmax(1) == tk).mean() for x in pk[m]]) for m in TK}
    p(f"| 正解率（いつも「逃げ」なら {(tk == 0).mean():.2%}） | {acc['B']:.2%} | {acc['BF']:.2%} | {acc['C']:.2%} | {(acc['C'] - acc['B']) * 100:+.2f}pt | {(acc['C'] - acc['BF']) * 100:+.2f}pt |")
    e5 = {m: np.mean([EV.ece(x, tk) for x in pk[m]]) for m in TK}
    ej = {m: np.mean([EV.ece(x.reshape(len(x), -1), w_[okt] * 5 + tk) for x in jt[m]]) for m in TK}
    for nm, e in (("ECE（5分類）", e5), ("ECE（1着の艇×決まり手）", ej)):
        p(f"| {nm} | {e['B']:.5f} | {e['BF']:.5f} | {e['C']:.5f} | {e['C'] - e['B']:+.5f} | {e['C'] - e['BF']:+.5f} |")
    J["tenkai|acc"], J["tenkai|ece5"], J["tenkai|ecej"] = acc, e5, ej
    p("\n| 決まり手 | 実際 | 予測の平均 B | BF | C | ECE B | BF | C | Brier B | BF | C |\n|---|---|---|---|---|---|---|---|---|---|---|")
    J["tenkai|per"] = {}
    for t in range(5):
        v = {m: (np.mean([x[:, t].mean() for x in pk[m]]), np.mean([bin_ece(x[:, t], one[:, t]) for x in pk[m]]),
                 np.mean([((x[:, t] - one[:, t]) ** 2).mean() for x in pk[m]])) for m in TK}
        J["tenkai|per"][MS.TECH_JA[t]] = {"actual": one[:, t].mean(), **v}
        p(f"| {MS.TECH_JA[t]} | {one[:, t].mean():.2%} | " + " | ".join(f"{v[m][q]:{f}}" for q, f in ((0, ".2%"), (1, ".4f"), (2, ".5f")) for m in TK) + " |")
    # ECE の差のぶれ（種42、日単位200回）
    u, inv = np.unique(days[okt], return_inverse=True)
    rng, bs = np.random.default_rng(0), []
    for _ in range(200):
        rows = np.repeat(np.arange(len(okt)), np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv])
        bs.append(EV.ece(pk["C"][0][rows], tk[rows]) - EV.ece(pk["B"][0][rows], tk[rows]))
    p(f"\n- ECE（5分類）の差 C−B（種42、日単位200回の95%区間）：[{np.percentile(bs, 2.5):+.5f}, {np.percentile(bs, 97.5):+.5f}]")
    for t in range(4):
        p(f"\n### 「{MS.TECH_JA[t]}」の確率の区間ごと（種42）\n| 区間 | " + " | ".join(f"{m}：数・予測・実際・実際÷予測" for m in TK) + " |\n|---|---|---|---|")
        bins = np.array([0, .02, .05, .1, .15, .2, .3, .4, .5, .6, .7, .8, 1.0001])
        for a, b in zip(bins[:-1], bins[1:]):
            c = []
            for m in TK:
                x = pk[m][0][:, t]
                k = (x >= a) & (x < b)
                c.append(f"{k.sum():,}・{x[k].mean():.3f}・{one[k, t].mean():.3f}・{one[k, t].mean() / x[k].mean():.3f}" if k.sum() >= 100 else f"{k.sum()}件")
            if any("・" in x for x in c):
                p(f"| {a:.2f}〜{min(b, 1):.2f} | " + " | ".join(c) + " |")

    p(f"\n## 上限の参考（評価には使わない値）：展開モデルに実際の本番STを入れた場合（6艇の本番STがそろう {up[0]['n']:,} レース、種の平均）")
    p("| 作り方 | 3連単 予測1位 | 上位3組 | 上位10組 | 対数損失 | 1着の当て | 3連複 予測1位 | 2連複 予測1位 | 決まり手の対数損失 | 決まり手の正解率 |\n|---|" + "---|" * 9)
    J["upper"] = {}
    for nm in ("A", "B", "C", "実際のSTを入れた展開モデル"):
        v = {k: float(np.mean([r[nm][k] for r in up])) for k in up[0][nm]}
        J["upper"][nm] = v
        p(f"| {nm} | {v['top1']:.2%} | {v['top3']:.2%} | {v['top10']:.2%} | {v['logloss']:.4f} | {v['first']:.2%} | {v['top1_3f']:.2%} | {v['top1_2t']:.2%} | " +
          (f"{v['tech_ll']:.4f} | {v['tech_acc']:.2%} |" if "tech_ll" in v else "- | - |"))

    imp = res[42]["C"]["importance"]
    imp = (imp / imp.sum()).sort_values(ascending=False)
    p("\n## 展開モデルの効いた特徴量（種42、寄与の割合の上位20）\n- " + "、".join(f"{k} {v:.1%}" for k, v in imp.head(20).items()))
    p(f"- ST差の11列の合計 {imp[[c for c in imp.index if c.startswith('sv_')]].sum():.1%}")
    p("\n## 時間\n| 種 | 本数（展開モデル） | " + " | ".join(k.split("（")[0] + ("" if "本数" not in k else "（内側）") for k in res[42]["C"]["seconds"]) + " | 全体（分） |\n|---|---|" + "---|" * (len(res[42]["C"]["seconds"]) + 1))
    for s in SEEDS:
        c = res[s]["C"]
        p(f"| {s} | {c['iterations']} | " + " | ".join(f"{v:.0f}秒" for v in c["seconds"].values()) + f" | {c['total_seconds'] / 60:.1f} |")
    p(f"- B の作り直しとの差の最大：{ {s: res[s]['C']['b_check'] for s in SEEDS} }")
    (M.OUT / "report_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    J.update({"summary": {"|".join(map(str, k)): v for k, v in summ.items()}, "rec": {"|".join(map(str, k)): v for k, v in recs.items()}, "weights": wsel})
    M.save_json("summary.json", J)
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
