"""実験（2026-12-18）：選手の決まり手の傾向。その2：比べる（experiment_technique.py train の結果を読む）。

base（今の67個）と tech（＋決まり手の18個）を、種 42・1・2 の平均と幅で比べる。検証は 2025-12-15〜2026-12-14。
差の95%区間は、レースごとの差（種3つの平均）を日を単位にブートストラップ（2000回）。
指標の定義は前回（experiment_relative_eval.py）と同じ。決まり手別・1着のコース別の内訳を足した。
決まり手（races.res_technique）は答え合わせの区分けにだけ使う（特徴量ではない）。

実行: .venv/Scripts/python.exe scripts/experiment_technique_eval.py → models/experiments/technique/report.md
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
import experiment_technique as E  # noqa: E402
from experiment_omura_eval import boot  # noqa: E402
from experiment_relative_eval import NAMES, PERMS, TRI_EDGES, WIN_EDGES, race_metrics  # noqa: E402
from train_model import payouts  # noqa: E402

V = ("base", "tech")
L = []


def out(m=""):
    L.append(m)
    print(m, flush=True)


def load(variant, seed):
    with open(E.OUT / f"res_{variant}_s{seed}.pkl", "rb") as f:
        return pickle.load(f)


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
    tech = pd.read_sql_query("SELECT race_id, res_technique FROM races WHERE race_date BETWEEN ? AND ?", con,
                             params=(E.V_START.isoformat(), E.T_END.isoformat())).set_index("race_id")["res_technique"]
    tech = pd.Series(ids).map(tech).fillna("不明").to_numpy()

    res, per, raw = {}, {}, {}
    for v in V:
        for s in E.SEEDS:
            r = load(v, s)
            assert (r["ids"] == ids).all()
            res[v, s], per[v, s] = race_metrics(r, pays, act, ok)
            raw[v, s] = r
    rng = np.random.default_rng(0)

    def ms(v, f):
        x = np.array([f(res[v, s]) for s in E.SEEDS], float)
        return x.mean(), x.min(), x.max()

    out("# 選手の決まり手の傾向：base（今の67個）と tech（＋決まり手の18個）の比較")
    out(f"\n- 検証 {E.V_START}〜{E.T_END}（{len(ids):,}レース）、学習 {E.A_START}〜{E.A_END}。方式 stage、本数・補正・しきい値は学習期間の最後の182日で決定（retrain.build_settings）。")
    out("- 値は種 42・1・2 の平均［最小〜最大］。差は tech−base（種ごとの差の平均）。95%区間はレースごとの差（種3つの平均）を日単位ブートストラップ。")
    for v in V:
        out(f"- {v}：" + "／".join(f"種{s} 本数={raw[v, s]['iterations']} しきい値={raw[v, s]['threshold']}" for s in E.SEEDS))

    out("\n## 1. 券種ごとの成績")
    out("| 券種 | 指標 | base | tech | 差 tech−base | 95%区間 |\n|---|---|---|---|---|---|")
    for bt in combos.BET_TYPES:
        has = np.all([per[k][bt]["has"] for k in per], axis=0)
        for key, nm, pk in (("logloss", "対数損失", "loss"), ("top1", "1位の的中", "hit"), ("top3", "上位3組", None),
                            ("top10", "上位10組", "top10"), ("rec_hit", "推奨の的中", None), ("rec_share", "推奨の割合", None)):
            f = (lambda x: f"{x:.4f}") if key == "logloss" else (lambda x: f"{x:.2%}")
            fd = (lambda x: f"{x:+.4f}") if key == "logloss" else (lambda x: f"{x:+.2%}")
            b, t = ms("base", lambda x: x[bt][key]), ms("tech", lambda x: x[bt][key])
            d = np.array([res["tech", s][bt][key] - res["base", s][bt][key] for s in E.SEEDS])
            ci = ""
            if pk:
                dv = np.mean([per["tech", s][bt][pk][has].astype(float) - per["base", s][bt][pk][has] for s in E.SEEDS], 0)
                lo, hi = boot(days[has], dv, rng)
                ci = f"[{fd(lo)}, {fd(hi)}]"
            out(f"| {NAMES[bt]} | {nm} | {f(b[0])} [{f(b[1])}〜{f(b[2])}] | {f(t[0])} [{f(t[1])}〜{f(t[2])}] | "
                f"{fd(d.mean())}（種ごと {', '.join(fd(x) for x in d)}） | {ci} |")

    out(f"\n## 2. 3連単の着順（1〜3着が決まった {ok.sum():,} レース）")
    out("| 指標 | base | tech | 差 |\n|---|---|---|---|")
    for key, nm in (("m1", "1着の予測精度"), ("c2", "本当の1着を与えたときの2着の当て"), ("c3", "本当の1・2着を与えたときの3着の当て")):
        b, t = ms("base", lambda x: x["order"][key]), ms("tech", lambda x: x["order"][key])
        d = np.array([res["tech", s]["order"][key] - res["base", s]["order"][key] for s in E.SEEDS])
        out(f"| {nm} | {b[0]:.2%} [{b[1]:.2%}〜{b[2]:.2%}] | {t[0]:.2%} [{t[1]:.2%}〜{t[2]:.2%}] | {d.mean():+.2%}（種ごと {', '.join(f'{x:+.2%}' for x in d)}） |")

    # 1着の艇のコース・決まり手別
    has = np.all([per[k]["sanrentan"]["has"] for k in per], axis=0)
    dl = {bt: np.mean([per["tech", s][bt]["loss"] - per["base", s][bt]["loss"] for s in E.SEEDS], 0) for bt in combos.BET_TYPES}
    dh = np.mean([per["tech", s]["sanrentan"]["hit"].astype(float) - per["base", s]["sanrentan"]["hit"] for s in E.SEEDS], 0)
    hb = np.mean([per["base", s]["sanrentan"]["hit"].astype(float) for s in E.SEEDS], 0)
    wc = np.full(len(ids), -1.0)
    has1 = act[:, 0] >= 0
    wc[has1] = crs[np.arange(len(ids))[has1], act[has1, 0]]
    # 1着の予測が当たったか（各種）：レースごと
    m1 = {}
    for v in V:
        acc = np.full((len(E.SEEDS), len(ids)), np.nan)
        for j, s in enumerate(E.SEEDS):
            tri = raw[v, s]["probs"]["sanrentan"].astype(float)
            M1 = np.stack([tri[:, PERMS[:, 0] == b].sum(1) for b in range(6)], 1)
            acc[j, has1] = (M1.argmax(1) == act[:, 0])[has1]
        m1[v] = acc.mean(0)
    first = test.drop_duplicates("race_id")
    venue = first["venue_code"].astype(int).to_numpy()
    grade = first["grade"].astype(object).where(first["grade"].notna(), "不明").astype(str).to_numpy()

    def table(title, key, keys, namef):
        out(f"\n### {title}\n| 区分 | レース | 2連複 対数損失の差 | 3連複 | 3連単 [95%区間] | 3連単 1位の的中 base→差 [95%区間] | 1着の予測精度 base→tech |\n|---|---|---|---|---|---|---|")
        better = cnt = 0
        for kv in keys:
            k = has & (key == kv)
            if k.sum() < 100:
                continue
            cnt += 1
            lo, hi = boot(days[k], dl["sanrentan"][k], rng)
            hl, hh = boot(days[k], dh[k], rng)
            better += dl["sanrentan"][k].mean() < 0
            out(f"| {namef(kv)} | {k.sum():,} | {dl['nirenpuku'][k].mean():+.4f} | {dl['sanrenpuku'][k].mean():+.4f} | "
                f"{dl['sanrentan'][k].mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | {hb[k].mean():.2%}→{dh[k].mean():+.2%} [{hl:+.2%}, {hh:+.2%}] | "
                f"{np.nanmean(m1['base'][k]):.2%}→{np.nanmean(m1['tech'][k]):.2%} |")
        out(f"（3連単の対数損失が改善した区分：{better}／{cnt}）")

    out("\n## 3. 1着の艇の進入コース別・決まり手別（差は tech−base、種3つの平均。負＝改善）")
    table("1着の艇の進入コース（展示の進入）", wc, [1, 2, 3, 4, 5, 6], lambda x: f"{int(x)}コース")
    table("決まり手", tech, ["逃げ", "まくり", "差し", "まくり差し", "抜き", "恵まれ"], str)

    out("\n## 4. 確率の信頼性（種3つを合算）")
    out("### 3連単の全120通り（実測÷予測）\n| 予測確率の区間 | base 組の数 | base 予測→実際 | base 実測÷予測 | tech 予測→実際 | tech 実測÷予測 |\n|---|---|---|---|---|---|")
    aidx = {tuple(t): i for i, t in enumerate(combos.PERMS)}
    ai = np.array([aidx[tuple(x)] for x in act[ok]])
    hit = np.zeros((ok.sum(), 120), bool)
    hit[np.arange(ok.sum()), ai] = True
    flats = {v: (np.concatenate([raw[v, s]["probs"]["sanrentan"][ok].astype(float).ravel() for s in E.SEEDS]),
                 np.tile(hit.ravel(), len(E.SEEDS))) for v in V}
    for a, b in zip(TRI_EDGES[:-1], TRI_EDGES[1:]):
        cells = []
        for v in V:
            p, h = flats[v]
            k = (p >= a) & (p < b)
            cells.append((k.sum() // len(E.SEEDS), p[k].mean(), h[k].mean()))
        (nb, pb, hb_), (_, pt, ht) = cells
        out(f"| {a * 100:.1f}〜{min(b, 1) * 100:.1f}% | {nb:,} | {pb:.2%}→{hb_:.2%} | {hb_ / pb:.2f} | {pt:.2%}→{ht:.2%} | {ht / pt:.2f} |")
    out("\n### 1着の確率（各艇。3連単から足したもの）\n| 確率の区間 | base 艇の数 | base 予測→実際 | tech 予測→実際 |\n|---|---|---|---|")
    y1 = (np.arange(6)[None, :] == act[ok][:, [0]])
    W = {v: (np.concatenate([res[v, s]["_M1"].ravel() for s in E.SEEDS]), np.tile(y1.ravel(), len(E.SEEDS))) for v in V}
    for a, b in zip(WIN_EDGES[:-1], WIN_EDGES[1:]):
        cells = []
        for v in V:
            p, h = W[v]
            k = (p >= a) & (p < b)
            cells.append((k.sum() // len(E.SEEDS), p[k].mean(), h[k].mean()))
        out(f"| {int(a * 100)}〜{int(min(b, 1) * 100)}% | {cells[0][0]:,} | {cells[0][1]:.1%}→{cells[0][2]:.1%} | {cells[1][1]:.1%}→{cells[1][2]:.1%} |")
    # コース別の1着確率の平均と実際
    out("\n### 進入コース別の1着確率の平均と実際の1着率（艇ごと）\n| コース | 艇の数 | base 予測 | tech 予測 | 実際 |\n|---|---|---|---|---|")
    c_ok = crs[ok]
    for c in range(1, 7):
        k = c_ok == c
        pb = np.mean([res["base", s]["_M1"][k].mean() for s in E.SEEDS])
        pt = np.mean([res["tech", s]["_M1"][k].mean() for s in E.SEEDS])
        out(f"| {c} | {k.sum():,} | {pb:.2%} | {pt:.2%} | {y1[k].mean():.2%} |")

    out("\n## 5. 攻めの強さで分けた1着の予測と実際（艇ごと、種3つの平均）")
    out("2〜6コースの艇を、自分の攻めの率 tk_att（前日までの1年、引き寄せ後）の5分位で分ける。\n"
        "| コース | 区分（tk_att） | 艇の数 | base 予測→実際（ずれ） | tech 予測→実際（ずれ） |\n|---|---|---|---|---|")
    att = test["tk_att"].to_numpy(float).reshape(-1, 6)[ok]
    for c in (2, 3, 4, 5):
        k0 = c_ok == c
        q = np.nanquantile(att[k0], [0, .2, .4, .6, .8, 1])
        for i in range(5):
            k = k0 & (att >= q[i]) & ((att < q[i + 1]) if i < 4 else (att <= q[i + 1]))
            y = y1[k].mean()
            pb = np.mean([res["base", s]["_M1"][k].mean() for s in E.SEEDS])
            pt = np.mean([res["tech", s]["_M1"][k].mean() for s in E.SEEDS])
            out(f"| {c} | 第{i + 1}（{q[i]:.3f}〜{q[i + 1]:.3f}） | {k.sum():,} | {pb:.1%}→{y:.1%}（{(y - pb) * 100:+.1f}） | {pt:.1%}→{y:.1%}（{(y - pt) * 100:+.1f}） |")
    out("\n1コースの艇を、逃げ損ね率 tk_miss の5分位で分ける。\n| 区分（tk_miss） | 艇の数 | base 予測→実際（ずれ） | tech 予測→実際（ずれ） |\n|---|---|---|---|")
    miss = test["tk_miss"].to_numpy(float).reshape(-1, 6)[ok]
    k0 = c_ok == 1
    q = np.nanquantile(miss[k0], [0, .2, .4, .6, .8, 1])
    for i in range(5):
        k = k0 & (miss >= q[i]) & ((miss < q[i + 1]) if i < 4 else (miss <= q[i + 1]))
        y = y1[k].mean()
        pb = np.mean([res["base", s]["_M1"][k].mean() for s in E.SEEDS])
        pt = np.mean([res["tech", s]["_M1"][k].mean() for s in E.SEEDS])
        out(f"| 第{i + 1}（{q[i]:.3f}〜{q[i + 1]:.3f}） | {k.sum():,} | {pb:.1%}→{y:.1%}（{(y - pb) * 100:+.1f}） | {pt:.1%}→{y:.1%}（{(y - pt) * 100:+.1f}） |")

    out("\n## 6. 特徴量の重要度（gain の割合、種3つの平均）")
    for name in ("win", "stage2", "stage3"):
        imp = pd.concat([raw["tech", s]["importance"][name] for s in E.SEEDS], axis=1).mean(1)
        imp = imp / imp.sum()
        rank = imp.rank(ascending=False).astype(int)
        newsum = imp[[c for c in E.TECH_FEATURES if c in imp]].sum()
        out(f"\n### {name}（新しい18個の合計 {newsum:.1%}）\n| 特徴量 | 割合 | 順位（{len(imp)}個中） |\n|---|---|---|")
        for c in sorted(E.TECH_FEATURES, key=lambda c: -imp.get(c, 0)):
            out(f"| {c} | {imp[c]:.2%} | {rank[c]} |")
        out("上位10：" + "、".join(f"{c} {imp[c]:.1%}" for c in imp.sort_values(ascending=False).index[:10]))
        bimp = pd.concat([raw["base", s]["importance"][name] for s in E.SEEDS], axis=1).mean(1)
        bimp = bimp / bimp.sum()
        chg = (imp.reindex(bimp.index) - bimp).sort_values()
        out("base から割合が大きく減った列（置き換わった可能性）：" + "、".join(f"{c} {bimp[c]:.1%}→{imp[c]:.1%}" for c in chg.index[:6]))

    out("\n## 7. 場・グレード別（差は tech−base）")
    table("場", venue, sorted(set(venue)), lambda x: config.VENUES.get(int(x), x))
    table("グレード", grade, sorted(set(grade)), str)

    (E.OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"保存 {E.OUT / 'report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
