"""実験（2026-12-18）：艇どうしの相対的な力。その2：比べる（experiment_relative.py train の結果を読む）。

base（今の特徴量）と rel（＋相対的な力）を、種 42・1・2 の平均と幅で比べる。検証は 2025-12-15〜2026-12-14。
差の95%区間は、レースごとの差（種3つの平均）を日を単位にブートストラップ（2000回）したもの。
3連単の着順の分析（1着の予測精度・1着を与えたときの2着・1・2着を与えたときの3着）、確率の信頼性、
1コースの艇を2・3コースとの全国勝率の差で分けた1着の予測と実際は、3連単の現状分析と同じ定義
（1〜3着がそれぞれ1艇に決まったレースだけ）。

実行: .venv/Scripts/python.exe scripts/experiment_relative_eval.py → models/experiments/relative/report.md
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from boatrace import combos, config  # noqa: E402
import experiment_relative as E  # noqa: E402
from experiment_omura_eval import boot  # noqa: E402
from train_model import evaluate, payouts, recommend_stats  # noqa: E402

NAMES = {"nirenpuku": "2連複", "sanrenpuku": "3連複", "sanrentan": "3連単"}
PERMS = np.array(combos.PERMS)
TRI_EDGES = [0, .002, .005, .01, .02, .03, .05, .075, .10, .15, .20, .30, 1.01]
WIN_EDGES = [0, .05, .1, .2, .3, .4, .5, .6, .7, 1.01]
GAP_BINS = [-10, -1, -0.3, 0.3, 1, 10]
GAP_LABELS = ["−1以下", "−1〜−0.3", "±0.3", "0.3〜1", "1以上"]
L = []


def out(m=""):
    L.append(m)
    print(m, flush=True)


def load(variant, seed):
    with open(E.OUT / f"res_{variant}_s{seed}.pkl", "rb") as f:
        return pickle.load(f)


def race_metrics(r, pays, act, ok):
    """1回分（案×種）の指標。レースごとの値（ブートストラップ用）も返す。"""
    m, per = {}, {}
    for bt, (_, labs) in combos.BET_TYPES.items():
        e = evaluate(r["ids"], r["probs"][bt].astype(float), pays[bt], labs)
        rc = recommend_stats(e, r["threshold"][bt])
        m[bt] = {"top1": e["top1"], "top3": e["top3"], "top10": e["top10"], "logloss": e["logloss"],
                 "rec_share": rc["share"], "rec_hit": rc["hit_rate"]}
        p = r["probs"][bt].astype(float)
        mask = np.array([[lab in pays[bt].get(i, {}) for lab in labs] for i in r["ids"]])
        per[bt] = {"loss": -np.log(np.clip((p * mask).sum(1), 1e-9, None)), "hit": mask[np.arange(len(p)), p.argmax(1)],
                   "top10": np.take_along_axis(mask, np.argsort(-p, 1)[:, :10], 1).any(1), "has": mask.any(1)}
    # 3連単の着順の分析（1〜3着が決まったレース）
    tri = r["probs"]["sanrentan"].astype(float)[ok]
    a = act[ok]
    R = np.arange(len(a))
    M1 = np.stack([tri[:, PERMS[:, 0] == b].sum(1) for b in range(6)], 1)
    m1 = M1.argmax(1) == a[:, 0]
    # 本当の1着を与えたときの2着：P(1着=a0, 2着=b) が最大の b
    P12 = np.zeros((len(a), 6, 6))
    for k, (i, j, _) in enumerate(combos.PERMS):
        P12[:, i, j] += tri[:, k]
    c2 = P12[R, a[:, 0]].argmax(1) == a[:, 1]
    P123 = np.zeros((len(a), 6, 6, 6))
    P123[:, PERMS[:, 0], PERMS[:, 1], PERMS[:, 2]] = tri
    c3 = P123[R, a[:, 0], a[:, 1]].argmax(1) == a[:, 2]
    m["order"] = {"m1": m1.mean(), "c2": c2.mean(), "c3": c3.mean()}
    m["_M1"] = M1
    return m, per


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    con = E.connect()
    df = pd.read_pickle(E.FEAT_PKL)
    test = df[(df["race_date"] >= E.V_START.isoformat()) & (df["race_date"] <= E.T_END.isoformat())].reset_index(drop=True)
    ids = test["race_id"].to_numpy().reshape(-1, 6)[:, 0]
    days = test["race_date"].to_numpy().reshape(-1, 6)[:, 0]
    pays = {bt: payouts(con, E.V_START.isoformat(), E.T_END.isoformat(), nm) for bt, (nm, _) in combos.BET_TYPES.items()}
    rk = test["res_rank"].to_numpy(float).reshape(-1, 6)
    act = np.full((len(ids), 3), -1)
    for k in range(3):
        hit = rk == k + 1
        act[:, k] = np.where(hit.sum(1) == 1, hit.argmax(1), -1)
    ok = (act >= 0).all(1)
    crs = test["course"].to_numpy(float).reshape(-1, 6)
    nat = test["nat_win_rate"].to_numpy(float).reshape(-1, 6)

    res, per, raw = {}, {}, {}
    for v in E.VARIANTS:
        for s in E.SEEDS:
            r = load(v, s)
            assert (r["ids"] == ids).all()
            res[v, s], per[v, s] = race_metrics(r, pays, act, ok)
            raw[v, s] = r
    rng = np.random.default_rng(0)

    def ms(v, f):
        x = np.array([f(res[v, s]) for s in E.SEEDS], float)
        return x.mean(), x.min(), x.max()

    out("# 相対的な力の特徴量：base（今）と rel（＋相対的な力）の比較")
    out(f"\n- 検証 {E.V_START}〜{E.T_END}（{len(ids):,}レース）、学習 {E.A_START}〜{E.A_END}。方式 stage、本数・補正・しきい値は学習期間の最後の182日で決定（retrain.build_settings）。")
    out("- 値は種 42・1・2 の平均［最小〜最大］。差は rel−base（種ごとの差の平均）。95%区間はレースごとの差（種3つの平均）を日単位ブートストラップ。")
    for v in E.VARIANTS:
        out(f"- {v}：" + "／".join(f"種{s} 本数={raw[v, s]['iterations']} 補正={raw[v, s]['adjust']} しきい値={raw[v, s]['threshold']}" for s in E.SEEDS))

    out("\n## 1. 券種ごとの成績")
    out("| 券種 | 指標 | base | rel | 差 rel−base | 95%区間 |\n|---|---|---|---|---|---|")
    for bt in combos.BET_TYPES:
        has = np.all([per[k][bt]["has"] for k in per], axis=0)
        for key, nm, fmt, pk in (("logloss", "対数損失", "{:.4f}", "loss"), ("top1", "1位の的中", "{:.2%}", "hit"),
                                 ("top3", "上位3組", "{:.2%}", None), ("top10", "上位10組", "{:.2%}", "top10"),
                                 ("rec_hit", "推奨の的中", "{:.2%}", None), ("rec_share", "推奨の割合", "{:.2%}", None)):
            b, r_ = ms("base", lambda x: x[bt][key]), ms("rel", lambda x: x[bt][key])
            d = np.array([res["rel", s][bt][key] - res["base", s][bt][key] for s in E.SEEDS])
            ci = ""
            if pk:
                dv = np.mean([per["rel", s][bt][pk][has].astype(float) - per["base", s][bt][pk][has] for s in E.SEEDS], 0)
                lo, hi = boot(days[has], dv, rng)
                ci = (f"[{lo:+.4f}, {hi:+.4f}]" if key == "logloss" else f"[{lo:+.2%}, {hi:+.2%}]")
            f = (lambda x: fmt.format(x))
            dd = f"{d.mean():+.4f}" if key == "logloss" else f"{d.mean():+.2%}"
            out(f"| {NAMES[bt]} | {nm} | {f(b[0])} [{f(b[1])}〜{f(b[2])}] | {f(r_[0])} [{f(r_[1])}〜{f(r_[2])}] | {dd}（種ごと {', '.join(f'{x:+.4f}' if key == 'logloss' else f'{x:+.2%}' for x in d)}） | {ci} |")

    out(f"\n## 2. 3連単の着順（1〜3着が決まった {ok.sum():,} レース）")
    out("| 指標 | base | rel | 差 |\n|---|---|---|---|")
    for key, nm in (("m1", "1着の予測精度"), ("c2", "本当の1着を与えたときの2着の当て"), ("c3", "本当の1・2着を与えたときの3着の当て")):
        b, r_ = ms("base", lambda x: x["order"][key]), ms("rel", lambda x: x["order"][key])
        out(f"| {nm} | {b[0]:.2%} [{b[1]:.2%}〜{b[2]:.2%}] | {r_[0]:.2%} [{r_[1]:.2%}〜{r_[2]:.2%}] | {r_[0] - b[0]:+.2%} |")

    out("\n## 3. 確率の信頼性（種3つを合算）")
    out("### 3連単の全120通り（実測÷予測）\n| 予測確率の区間 | base 組の数 | base 予測→実際 | base 実測÷予測 | rel 予測→実際 | rel 実測÷予測 |\n|---|---|---|---|---|---|")
    aidx = {tuple(t): i for i, t in enumerate(combos.PERMS)}
    ai = np.array([aidx[tuple(x)] for x in act[ok]])
    hit = np.zeros((ok.sum(), 120), bool)
    hit[np.arange(ok.sum()), ai] = True
    flats = {v: (np.concatenate([raw[v, s]["probs"]["sanrentan"][ok].astype(float).ravel() for s in E.SEEDS]),
                 np.tile(hit.ravel(), len(E.SEEDS))) for v in E.VARIANTS}
    for a, b in zip(TRI_EDGES[:-1], TRI_EDGES[1:]):
        cells = []
        for v in E.VARIANTS:
            p, h = flats[v]
            k = (p >= a) & (p < b)
            cells.append((k.sum() // len(E.SEEDS), p[k].mean(), h[k].mean()))
        (nb, pb, hb), (_, pr, hr) = cells
        out(f"| {a * 100:.1f}〜{min(b, 1) * 100:.1f}% | {nb:,} | {pb:.2%}→{hb:.2%} | {hb / pb:.2f} | {pr:.2%}→{hr:.2%} | {hr / pr:.2f} |")
    out("\n### 1着の確率（各艇。3連単から足したもの）\n| 確率の区間 | base 艇の数 | base 予測→実際 | rel 予測→実際 |\n|---|---|---|---|")
    y1 = (np.arange(6)[None, :] == act[ok][:, [0]])
    W = {v: (np.concatenate([res[v, s]["_M1"].ravel() for s in E.SEEDS]), np.tile(y1.ravel(), len(E.SEEDS))) for v in E.VARIANTS}
    for a, b in zip(WIN_EDGES[:-1], WIN_EDGES[1:]):
        cells = []
        for v in E.VARIANTS:
            p, h = W[v]
            k = (p >= a) & (p < b)
            cells.append((k.sum() // len(E.SEEDS), p[k].mean(), h[k].mean()))
        out(f"| {int(a * 100)}〜{int(min(b, 1) * 100)}% | {cells[0][0]:,} | {cells[0][1]:.1%}→{cells[0][2]:.1%} | {cells[1][1]:.1%}→{cells[1][2]:.1%} |")

    out("\n## 4. 1コースの艇：2・3コースの強い方との全国勝率の差（1コース−相手）別の1着の予測と実際（種3つの平均）")
    out("| 差 | 艇の数 | base 予測→実際（ずれ） | rel 予測→実際（ずれ） | base 2着 予測→実際 | rel 2着 予測→実際 |\n|---|---|---|---|---|---|")
    c_ok, n_ok = crs[ok], nat[ok]
    i1 = np.where((c_ok == 1).any(1), (c_ok == 1).argmax(1), -1)
    v23 = np.where((c_ok == 2) | (c_ok == 3), n_ok, np.nan)
    with np.errstate(all="ignore"):
        gap = n_ok[np.arange(len(c_ok)), np.maximum(i1, 0)] - np.nanmax(v23, 1)
    gap[i1 < 0] = np.nan
    grp = pd.cut(gap, GAP_BINS, labels=GAP_LABELS)
    y_1 = act[ok][:, 0] == i1
    y_2 = act[ok][:, 1] == i1
    p1 = {v: np.mean([res[v, s]["_M1"][np.arange(len(i1)), np.maximum(i1, 0)] for s in E.SEEDS], 0) for v in E.VARIANTS}
    p2 = {}
    for v in E.VARIANTS:
        acc = []
        for s in E.SEEDS:
            tri = raw[v, s]["probs"]["sanrentan"][ok].astype(float)
            M2 = np.stack([tri[:, PERMS[:, 1] == b].sum(1) for b in range(6)], 1)
            acc.append(M2[np.arange(len(i1)), np.maximum(i1, 0)])
        p2[v] = np.mean(acc, 0)
    for g in GAP_LABELS:
        k = np.asarray(grp == g)
        yb = y_1[k].mean()
        out(f"| {g} | {k.sum():,} | {p1['base'][k].mean():.1%}→{yb:.1%}（{(yb - p1['base'][k].mean()) * 100:+.1f}） | "
            f"{p1['rel'][k].mean():.1%}→{yb:.1%}（{(yb - p1['rel'][k].mean()) * 100:+.1f}） | "
            f"{p2['base'][k].mean():.1%}→{y_2[k].mean():.1%} | {p2['rel'][k].mean():.1%}→{y_2[k].mean():.1%} |")

    out("\n## 5. 特徴量の重要度（gain の割合、種3つの平均）")
    for name in ("win", "stage2", "stage3"):
        imp = pd.concat([raw["rel", s]["importance"][name] for s in E.SEEDS], axis=1).mean(1)
        imp = imp / imp.sum()
        rank = imp.rank(ascending=False).astype(int)
        newsum = imp[[c for c in E.REL_FEATURES if c in imp]].sum()
        out(f"\n### {name}（新しい12個の合計 {newsum:.1%}）\n| 特徴量 | 割合 | 順位（{len(imp)}個中） |\n|---|---|---|")
        for c in E.REL_FEATURES:
            out(f"| {c} | {imp[c]:.2%} | {rank[c]} |")
        out("上位10：" + "、".join(f"{c} {imp[c]:.1%}" for c in imp.sort_values(ascending=False).index[:10]))

    out("\n## 6. 場・グレード・1着のコース別（3連単の対数損失の差 rel−base、種3つの平均。負＝改善）")
    has = np.all([per[k]["sanrentan"]["has"] for k in per], axis=0)
    dl = {bt: np.mean([per["rel", s][bt]["loss"] - per["base", s][bt]["loss"] for s in E.SEEDS], 0) for bt in combos.BET_TYPES}
    dh = np.mean([per["rel", s]["sanrentan"]["hit"].astype(float) - per["base", s]["sanrentan"]["hit"] for s in E.SEEDS], 0)
    first = test.drop_duplicates("race_id")
    venue = first["venue_code"].astype(int).to_numpy()
    grade = first["grade"].astype(object).where(first["grade"].notna(), "不明").astype(str).to_numpy()
    wc = np.full(len(ids), -1.0)
    has1 = act[:, 0] >= 0
    wc[has1] = crs[np.arange(len(ids))[has1], act[has1, 0]]
    for title, key, names in (("場", venue, config.VENUES), ("グレード", grade, None), ("1着の艇の進入コース", wc, None)):
        out(f"\n### {title}\n| 区分 | レース | 2連複 | 3連複 | 3連単 | 3連単 1位の的中の差 |\n|---|---|---|---|---|---|")
        better = 0
        keys = sorted(set(key[has]))
        for kv in keys:
            k = has & (key == kv)
            if k.sum() < 100:
                continue
            lo, hi = boot(days[k], dl["sanrentan"][k], rng)
            better += dl["sanrentan"][k].mean() < 0
            nm = names.get(int(kv), kv) if names else (f"{int(kv)}コース" if title.startswith("1着") else kv)
            out(f"| {nm} | {k.sum():,} | {dl['nirenpuku'][k].mean():+.4f} | {dl['sanrenpuku'][k].mean():+.4f} | "
                f"{dl['sanrentan'][k].mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | {dh[k].mean():+.2%} |")
        out(f"（3連単の対数損失が改善した区分：{better}／{len([kv for kv in keys if (has & (key == kv)).sum() >= 100])}）")
    out("\n### 1コースの艇の勝率の差の区分別（全レースのうち区分が付くもの）")
    out("| 差 | レース | 3連単 対数損失の差 [95%区間] | 3連単 1位の的中の差 |\n|---|---|---|---|")
    i1a = np.where((crs == 1).any(1), (crs == 1).argmax(1), -1)
    v23a = np.where((crs == 2) | (crs == 3), nat, np.nan)
    with np.errstate(all="ignore"):
        gapa = nat[np.arange(len(crs)), np.maximum(i1a, 0)] - np.nanmax(v23a, 1)
    gapa[i1a < 0] = np.nan
    grpa = pd.cut(gapa, GAP_BINS, labels=GAP_LABELS)
    for g in GAP_LABELS:
        k = has & np.asarray(grpa == g)
        lo, hi = boot(days[k], dl["sanrentan"][k], rng)
        out(f"| {g} | {k.sum():,} | {dl['sanrentan'][k].mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | {dh[k].mean():+.2%} |")

    (E.OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"保存 {E.OUT / 'report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
