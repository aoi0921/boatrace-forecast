"""実験（2026-12-18）：決まり手の傾向の少ない版。比べる（experiment_technique_small.py train の結果を読む）。

base・tech・tech_small（と、あれば tech_small_fix）を種 42・1・2 の平均［最小〜最大］で並べる。検証 2025-12-15〜2026-12-14。
差の95%区間は、レースごとの差（種3つの平均）を日を単位にブートストラップ（2000回）。指標の定義は前回と同じ
（experiment_relative_eval.race_metrics）。決まり手（races.res_technique）は答え合わせの区分けにだけ使う。

実行: .venv/Scripts/python.exe scripts/experiment_technique_small_eval.py → models/experiments/technique_small/report.md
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
import experiment_technique as ET  # noqa: E402
import experiment_technique_small as E  # noqa: E402
from experiment_omura_eval import boot  # noqa: E402
from experiment_relative_eval import NAMES, PERMS, TRI_EDGES, WIN_EDGES, race_metrics  # noqa: E402
from train_model import payouts  # noqa: E402

V = [v for v in E.VARIANTS if all((E.OUT / f"res_{v}_s{s}.pkl").exists() for s in ET.SEEDS)]
CMP = [(v, "base") for v in V[1:]] + [(v, "tech") for v in V[2:]]   # 並べる差
L = []


def out(m=""):
    L.append(m)
    print(m, flush=True)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    con = ET.connect()
    df = pd.read_pickle(E.FEAT_PKL)
    test = df[(df["race_date"] >= ET.V_START.isoformat()) & (df["race_date"] <= ET.T_END.isoformat())].reset_index(drop=True)
    ids = test["race_id"].to_numpy().reshape(-1, 6)[:, 0]
    days = test["race_date"].to_numpy().reshape(-1, 6)[:, 0]
    pays = {bt: payouts(con, ET.V_START.isoformat(), ET.T_END.isoformat(), nm) for bt, (nm, _) in combos.BET_TYPES.items()}
    rk = test["res_rank"].to_numpy(float).reshape(-1, 6)
    act = np.full((len(ids), 3), -1)
    for k in range(3):
        hit = rk == k + 1
        act[:, k] = np.where(hit.sum(1) == 1, hit.argmax(1), -1)
    ok = (act >= 0).all(1)
    crs = test["course"].to_numpy(float).reshape(-1, 6)
    tech = pd.read_sql_query("SELECT race_id, res_technique FROM races WHERE race_date BETWEEN ? AND ?", con,
                             params=(ET.V_START.isoformat(), ET.T_END.isoformat())).set_index("race_id")["res_technique"]
    tech = pd.Series(ids).map(tech).fillna("不明").to_numpy()
    res, per, raw = {}, {}, {}
    for v in V:
        for s in ET.SEEDS:
            r = pickle.loads((E.OUT / f"res_{v}_s{s}.pkl").read_bytes())
            assert (r["ids"] == ids).all()
            res[v, s], per[v, s] = race_metrics(r, pays, act, ok)
            raw[v, s] = r
    rng = np.random.default_rng(0)
    ms = lambda v, f: (lambda x: (x.mean(), x.min(), x.max()))(np.array([f(res[v, s]) for s in ET.SEEDS], float))  # noqa: E731

    out(f"# 決まり手の傾向の少ない版：{'・'.join(V)} の比較")
    out(f"\n- 検証 {ET.V_START}〜{ET.T_END}（{len(ids):,}レース）、学習 {ET.A_START}〜{ET.A_END}。方式 stage、本数・補正・しきい値は学習期間の最後の182日で決定。")
    out("- 値は種 42・1・2 の平均［最小〜最大］。差は種ごとの差の平均、95%区間はレースごとの差（種3つの平均）を日単位ブートストラップ。")
    for v in V:
        out(f"- {v}（{len(raw[v, 42]['features'])}個）：" + "／".join(
            f"種{s} 本数={raw[v, s]['iterations']} しきい値={ {k: round(x, 3) for k, x in raw[v, s]['threshold'].items()} }" for s in ET.SEEDS))

    out("\n## 1. 券種ごとの成績")
    out("| 券種 | 指標 | " + " | ".join(V) + " | " + " | ".join(f"{a}−{b} [95%区間]" for a, b in CMP) + " |")
    out("|---|---|" + "---|" * (len(V) + len(CMP)))
    for bt in combos.BET_TYPES:
        has = np.all([per[k][bt]["has"] for k in per], axis=0)
        for key, nm, pk in (("logloss", "対数損失", "loss"), ("top1", "1位の的中", "hit"), ("top3", "上位3組", None),
                            ("top10", "上位10組", "top10"), ("rec_hit", "推奨の的中", "rec"), ("rec_share", "推奨の割合", None)):
            f = (lambda x: f"{x:.4f}") if key == "logloss" else (lambda x: f"{x:.2%}")
            fd = (lambda x: f"{x:+.4f}") if key == "logloss" else (lambda x: f"{x * 100:+.2f}")
            cells = [f"{f(m[0])} [{f(m[1])}〜{f(m[2])}]" for m in (ms(v, lambda x: x[bt][key]) for v in V)]
            for a, b in CMP:
                d = np.mean([res[a, s][bt][key] - res[b, s][bt][key] for s in ET.SEEDS])
                ci = ""
                if pk in ("loss", "hit", "top10"):
                    dv = np.mean([per[a, s][bt][pk][has].astype(float) - per[b, s][bt][pk][has] for s in ET.SEEDS], 0)
                    lo, hi = boot(days[has], dv, rng)
                    ci = f" [{fd(lo)}, {fd(hi)}]"
                elif pk == "rec":   # 推奨の的中率の差：推奨したレースだけの的中を日単位で（比の差）
                    lo, hi = rec_ci(per, raw, a, b, bt, has, days, rng)
                    ci = f" [{fd(lo)}, {fd(hi)}]"
                cells.append(fd(d) + ci)
            out(f"| {NAMES[bt]} | {nm} | " + " | ".join(cells) + " |")
    out("（的中・割合の差はポイント。推奨の的中の区間は、種ごとの推奨レースの的中率の差を日単位で作り直したもの）")

    out(f"\n## 2. 3連単の着順（1〜3着が決まった {ok.sum():,} レース）")
    out("| 指標 | " + " | ".join(V) + " | " + " | ".join(f"{a}−{b}" for a, b in CMP) + " |\n|---|" + "---|" * (len(V) + len(CMP)))
    for key, nm in (("m1", "1着の予測精度"), ("c2", "本当の1着を与えたときの2着"), ("c3", "本当の1・2着を与えたときの3着")):
        cells = [f"{m[0]:.2%} [{m[1]:.2%}〜{m[2]:.2%}]" for m in (ms(v, lambda x: x["order"][key]) for v in V)]
        cells += [f"{np.mean([res[a, s]['order'][key] - res[b, s]['order'][key] for s in ET.SEEDS]) * 100:+.2f}" for a, b in CMP]
        out(f"| {nm} | " + " | ".join(cells) + " |")

    has = np.all([per[k]["sanrentan"]["has"] for k in per], axis=0)
    wc = np.full(len(ids), -1.0)
    has1 = act[:, 0] >= 0
    wc[has1] = crs[np.arange(len(ids))[has1], act[has1, 0]]
    dl = {(a, b): np.mean([per[a, s]["sanrentan"]["loss"] - per[b, s]["sanrentan"]["loss"] for s in ET.SEEDS], 0) for a, b in CMP}
    dh = {(a, b): np.mean([per[a, s]["sanrentan"]["hit"].astype(float) - per[b, s]["sanrentan"]["hit"] for s in ET.SEEDS], 0) for a, b in CMP}
    hb = np.mean([per["base", s]["sanrentan"]["hit"].astype(float) for s in ET.SEEDS], 0)
    first = test.drop_duplicates("race_id")
    venue = first["venue_code"].astype(int).to_numpy()
    grade = first["grade"].astype(object).where(first["grade"].notna(), "不明").astype(str).to_numpy()

    def table(title, key, keys, namef, pairs=CMP, hit=True):
        hd = " | ".join(f"{a}−{b} 対数損失 [95%]" + (f" | {a}−{b} 1位 [95%]" if hit else "") for a, b in pairs)
        out(f"\n### {title}\n| 区分 | レース | base 1位の的中 | {hd} |\n|---|---|---|" + "---|" * (len(pairs) * (2 if hit else 1)))
        better = {p: 0 for p in pairs}
        cnt = 0
        for kv in keys:
            k = has & (key == kv)
            if k.sum() < 100:
                continue
            cnt += 1
            cells = []
            for pr in pairs:
                lo, hi = boot(days[k], dl[pr][k], rng)
                better[pr] += dl[pr][k].mean() < 0
                cells.append(f"{dl[pr][k].mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
                if hit:
                    hl, hh = boot(days[k], dh[pr][k], rng)
                    cells.append(f"{dh[pr][k].mean() * 100:+.2f} [{hl * 100:+.2f}, {hh * 100:+.2f}]")
            out(f"| {namef(kv)} | {k.sum():,} | {hb[k].mean():.2%} | " + " | ".join(cells) + " |")
        out("（3連単の対数損失が改善した区分：" + "、".join(f"{a}−{b} {better[a, b]}／{cnt}" for a, b in pairs) + "）")

    out("\n## 3. 1着の艇の進入コース別・決まり手別（3連単。負＝改善、1位の的中の差はポイント）")
    table("1着の艇の進入コース（展示の進入）", wc, [1, 2, 3, 4, 5, 6], lambda x: f"{int(x)}コース")
    table("決まり手", tech, ["逃げ", "まくり", "差し", "まくり差し", "抜き", "恵まれ"], str)

    out("\n## 4. 確率の信頼性（種3つを合算）")
    out("### 3連単の全120通り（実測÷予測）\n| 予測確率の区間 | base 組の数 | " + " | ".join(f"{v} 予測→実際（実測÷予測）" for v in V) + " |\n|---|---|" + "---|" * len(V))
    aidx = {tuple(t): i for i, t in enumerate(combos.PERMS)}
    ai = np.array([aidx[tuple(x)] for x in act[ok]])
    hitm = np.zeros((ok.sum(), 120), bool)
    hitm[np.arange(ok.sum()), ai] = True
    flats = {v: (np.concatenate([raw[v, s]["probs"]["sanrentan"][ok].astype(float).ravel() for s in ET.SEEDS]),
                 np.tile(hitm.ravel(), len(ET.SEEDS))) for v in V}
    for a, b in zip(TRI_EDGES[:-1], TRI_EDGES[1:]):
        cells, nb = [], 0
        for v in V:
            p, h = flats[v]
            k = (p >= a) & (p < b)
            nb = nb or k.sum() // len(ET.SEEDS)
            cells.append(f"{p[k].mean():.2%}→{h[k].mean():.2%}（{h[k].mean() / p[k].mean():.2f}）")
        out(f"| {a * 100:.1f}〜{min(b, 1) * 100:.1f}% | {nb:,} | " + " | ".join(cells) + " |")
    out("\n### 1着の確率（各艇。3連単から足したもの）\n| 確率の区間 | base 艇の数 | " + " | ".join(f"{v} 予測→実際" for v in V) + " |\n|---|---|" + "---|" * len(V))
    y1 = (np.arange(6)[None, :] == act[ok][:, [0]])
    W = {v: (np.concatenate([res[v, s]["_M1"].ravel() for s in ET.SEEDS]), np.tile(y1.ravel(), len(ET.SEEDS))) for v in V}
    for a, b in zip(WIN_EDGES[:-1], WIN_EDGES[1:]):
        cells = []
        for v in V:
            p, h = W[v]
            k = (p >= a) & (p < b)
            cells.append(f"{p[k].mean():.1%}→{h[k].mean():.1%}")
        nb = ((W["base"][0] >= a) & (W["base"][0] < b)).sum() // len(ET.SEEDS)
        out(f"| {int(a * 100)}〜{int(min(b, 1) * 100)}% | {nb:,} | " + " | ".join(cells) + " |")
    out("\n### 進入コース別の1着確率の平均と実際\n| コース | 艇の数 | " + " | ".join(V) + " | 実際 |\n|---|---|" + "---|" * (len(V) + 1))
    c_ok = crs[ok]
    for c in range(1, 7):
        k = c_ok == c
        out(f"| {c} | {k.sum():,} | " + " | ".join(f"{np.mean([res[v, s]['_M1'][k].mean() for s in ET.SEEDS]):.2%}" for v in V)
            + f" | {y1[k].mean():.2%} |")

    out("\n## 5. 特徴量の重要度（gain の割合、種3つの平均。学習期間で学習したモデル）")
    for v in V[2:]:
        new = [c for c in raw[v, 42]["features"] if c not in ET.BASE]
        for name in ("win", "stage2", "stage3"):
            imp = pd.concat([raw[v, s]["importance"][name] for s in ET.SEEDS], axis=1).mean(1)
            imp = imp / imp.sum()
            rank = imp.rank(ascending=False).astype(int)
            out(f"\n### {v} {name}（新しい{len(new)}個の合計 {imp[[c for c in new if c in imp]].sum():.1%}、{len(imp)}個中の順位）")
            out("、".join(f"{c} {imp[c]:.2%}（{rank[c]}位）" for c in sorted(new, key=lambda c: -imp.get(c, 0))))
            out("上位10：" + "、".join(f"{c} {imp[c]:.1%}" for c in imp.sort_values(ascending=False).index[:10]))

    out("\n## 6. 場・グレード別（3連単の対数損失の差）")
    table("場", venue, sorted(set(venue)), lambda x: config.VENUES.get(int(x), x), hit=False)
    table("グレード", grade, sorted(set(grade)), str, hit=False)
    (E.OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"保存 {E.OUT / 'report.md'}", flush=True)
    return 0


def rec_ci(per, raw, a, b, bt, has, days, rng, n_boot=2000):
    """推奨の的中率の差（a−b、種3つの平均）の95%区間。日を単位に作り直し、各回で推奨レースの的中率を数え直す。"""
    ud, inv = np.unique(days, return_inverse=True)
    sums = {}
    for v in (a, b):
        for s in ET.SEEDS:
            r = raw[v, s]
            p = r["probs"][bt].astype(float)
            rec = p.max(1) >= r["threshold"][bt]
            hit = per[v, s][bt]["hit"] & rec
            sums[v, s] = (np.bincount(inv, rec & has, len(ud)), np.bincount(inv, hit & has, len(ud)))
    out_d = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(ud), len(ud)), minlength=len(ud))
        rate = lambda v: np.mean([(sums[v, s][1] * w).sum() / (sums[v, s][0] * w).sum() for s in ET.SEEDS])  # noqa: E731
        out_d.append(rate(a) - rate(b))
    return np.percentile(out_d, [2.5, 97.5])


if __name__ == "__main__":
    sys.exit(main())
