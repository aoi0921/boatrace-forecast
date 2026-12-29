"""実験（2026-12-21）本番STの分布モデル：STモデル単体の評価（開発期間 2025-12-15〜2026-12-14）。
scripts/experiment_st.py evalst から呼ぶ。出力 models/experiments/st/st_unit.md・st_unit.json

比べるもの
  モデル        ：分位点モデル（0.1/0.5/0.9）＋レース共通 c と艇ごと z を分けた残差の分布（本番の作り方）
  モデル（独立）：同じ分位点モデルで、残差を分けずに艇ごとに独立に抜いた場合（レース共通を無視した作り方。比較用）
  基準          ：選手の直近30走の平均ST（無ければ全選手×コースの平均）だけ。分位点は基準の残差の分位点を足す
  基準（分けた）：基準に、レース共通と艇ごとを分けた残差の分布を使った場合
基準の残差の分布は、モデルと同じく学習期間の最後の182日（区切り6・7）の実際の残差から作る（開発期間は見ない）。
ST差の出来事は、展示の進入で隣（内側）の艇・1コースの艇との比較（実際の値は本番ST。両方に ST がある艇だけ）。
"""
import json
import pickle
import time

import numpy as np
import pandas as pd

import experiment_st as X
import experiment_multistage as E
from boatrace import st_model as S

EVENTS = {"sts_p_in05": ("in", 0.05), "sts_p_in10": ("in", 0.10), "sts_p_c1_05": ("c1", 0.05), "sts_p_c1_10": ("c1", 0.10)}
EV_JA = {"sts_p_in05": "内側の艇より0.05秒以上早い", "sts_p_in10": "内側の艇より0.10秒以上早い",
         "sts_p_c1_05": "1コースより0.05秒以上早い", "sts_p_c1_10": "1コースより0.10秒以上早い",
         "sts_p_top": "6艇で最も早い", "sts_p_f": "ST が0未満（F）"}
BINS = np.array([0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0001])


def actual_events(y6: np.ndarray, course: np.ndarray) -> dict:
    ci = S.course_index(course)
    n = len(y6)
    pad = np.concatenate([y6, np.full((n, 1), np.nan)], 1)
    byc = pad[np.arange(n)[:, None], np.where(ci < 0, 6, ci)]
    cp = np.clip(course, 1, 6)
    inner = byc[np.arange(n)[:, None], cp - 1]
    c1 = np.where(cp == 1, np.nan, byc[:, 1][:, None])
    out = {}
    for k, (kind, d) in EVENTS.items():
        ref = inner if kind == "in" else c1
        ok = ~np.isnan(ref) & ~np.isnan(y6)
        out[k] = np.where(ok, (y6 <= ref - d + 1e-9).astype(float), np.nan)
    with np.errstate(invalid="ignore"):
        rk = np.where(np.isnan(y6), np.nan, (y6[:, :, None] > y6[:, None, :]).sum(2) + 1)
    full = (~np.isnan(y6)).sum(1) == 6
    out["sts_p_top"] = np.where(full[:, None], (rk == 1).astype(float), np.nan)
    out["rank"] = np.where(full[:, None], rk, np.nan)
    out["sts_p_f"] = np.where(np.isnan(y6), np.nan, (y6 < 0).astype(float))
    return out


def binary_scores(p, a):
    ok = ~np.isnan(p) & ~np.isnan(a)
    p, a = np.clip(p[ok], 1e-4, 1 - 1e-4), a[ok]
    rel = []
    idx = np.clip(np.digitize(p, BINS) - 1, 0, len(BINS) - 2)
    for b in range(len(BINS) - 1):
        m = idx == b
        if m.sum() >= 50:
            rel.append({"from": float(BINS[b]), "to": float(min(BINS[b + 1], 1)), "n": int(m.sum()),
                        "pred": float(p[m].mean()), "actual": float(a[m].mean())})
    ece = sum(r["n"] * abs(r["pred"] - r["actual"]) for r in rel) / max(1, sum(r["n"] for r in rel))
    return {"n": int(ok.sum()), "pred": float(p.mean()), "actual": float(a.mean()),
            "brier": float(np.mean((p - a) ** 2)), "logloss": float(-np.mean(a * np.log(p) + (1 - a) * np.log(1 - p))),
            "ece": float(ece), "rel": rel}


def run() -> None:
    df = X.load_feat()
    y = pd.read_pickle(X.TGT_PKL)["y_st"].to_numpy(float)
    qq = pickle.load(open(X.Q_PKL, "rb"))
    pools = pickle.load(open(X.POOL_PKL, "rb"))
    q, blk = qq["q"], qq["block"]
    cn = pd.read_pickle(X.STC_PKL)
    sth = S.rates(cn, X.load_k())
    pc = (cn["pc_st_sum"] / cn["pc_st_ok"].replace(0, np.nan)).to_numpy(float)
    b50 = np.where(np.isnan(sth["sth_mean30"].to_numpy(float)), pc, sth["sth_mean30"].to_numpy(float))
    inner = np.isin(blk, [X.INNER_BLOCK, X.INNER_BLOCK + 1]) & ~np.isnan(y) & ~np.isnan(b50)
    e_in = y[inner] - b50[inner]
    off = np.quantile(e_in, [0.1, 0.5, 0.9])
    qb = np.stack([b50 + off[0], b50 + off[1], b50 + off[2]], 1)          # 基準の分位点
    qb_sim = np.stack([b50 - 0.5, b50, b50 + 0.5], 1)                     # s＝1（残差をそのまま抜く）
    ri, wb = X.race_rows(df), X.wbin_rows(df)
    pb = {"dec": S.make_pools(y[inner], qb_sim[inner], ri[inner], wb[inner]),
          "indep": S.make_pools(y[inner], qb_sim[inner], ri[inner], wb[inner], decompose=False)}
    dv = blk == X.DEV
    ok = dv & ~np.isnan(y)
    L, J = [], {}
    p = L.append
    p(f"# STモデル単体の評価（開発期間 {E.V_START}〜{E.T_END}、本番ST がある {ok.sum():,} 艇）")
    p("")
    p("## 中心と分位点")
    p("| 作り方 | 相関（中心と本番ST） | 順位相関 | レース内の相対の相関 | 分位点損失 0.1 | 0.5 | 0.9 | 0.1〜0.9 に入る割合 | 0.1 未満 | 0.9 超 |")
    p("|---|---|---|---|---|---|---|---|---|---|")
    n = len(df) // 6
    y6 = y.reshape(n, 6)
    for name, qq_ in (("モデル（分位点）", q), ("基準（直近30走の平均）", qb)):
        c50 = qq_[:, 1]
        m = ok & ~np.isnan(c50)
        rel_y = (y6 - np.nanmean(y6, 1, keepdims=True)).reshape(-1)
        c6 = c50.reshape(n, 6)
        rel_c = (c6 - np.nanmean(c6, 1, keepdims=True)).reshape(-1)
        r = {"corr": float(np.corrcoef(c50[m], y[m])[0, 1]),
             "spearman": float(pd.Series(c50[m]).corr(pd.Series(y[m]), method="spearman")),
             "corr_rel": float(np.corrcoef(rel_c[m], rel_y[m])[0, 1])}
        for j, a in enumerate(S.ALPHAS):
            r[f"pinball_{a}"] = S.pinball(y[m], qq_[m, j], a)
        r["cover"] = float(((y[m] >= qq_[m, 0]) & (y[m] <= qq_[m, 2])).mean())
        r["below"] = float((y[m] < qq_[m, 0]).mean())
        r["above"] = float((y[m] > qq_[m, 2]).mean())
        J[name] = r
        p(f"| {name} | {r['corr']:.3f} | {r['spearman']:.3f} | {r['corr_rel']:.3f} | {r['pinball_0.1']:.5f} | "
          f"{r['pinball_0.5']:.5f} | {r['pinball_0.9']:.5f} | {r['cover']:.1%} | {r['below']:.1%} | {r['above']:.1%} |")
    p("")
    p("### コース別（モデル）：0.1〜0.9 に入る割合・中心の平均・本番ST の平均")
    p("| 展示コース | 艇 | 入る割合 | 0.1 未満 | 0.9 超 | 中心の平均 | 本番ST の平均 | 幅（0.9−0.1）の平均 |")
    p("|---|---|---|---|---|---|---|---|")
    crs = df["course"].to_numpy(int)
    for c in range(1, 7):
        m = ok & (crs == c)
        p(f"| {c} | {m.sum():,} | {((y[m] >= q[m, 0]) & (y[m] <= q[m, 2])).mean():.1%} | {(y[m] < q[m, 0]).mean():.1%} | "
          f"{(y[m] > q[m, 2]).mean():.1%} | {q[m, 1].mean():.4f} | {y[m].mean():.4f} | {(q[m, 2] - q[m, 0]).mean():.4f} |")
    p("")
    # ST差の確率
    dvr = np.flatnonzero(blk[::6] == X.DEV)
    q3, course, wbr = X._setup_sim(df, q)
    qb3 = qb_sim.reshape(n, 6, 3)
    U = S.uniforms(X.n_draw())
    t0 = time.time()
    sims = {"モデル": S.simulate(q3[dvr], course[dvr], wbr[dvr], pools[X.DEV], *U)}
    t_sim = time.time() - t0
    sims["モデル（独立）"] = S.simulate(q3[dvr], course[dvr], wbr[dvr], pools[(X.DEV, "indep")], *U)
    sims["基準"] = S.simulate(qb3[dvr], course[dvr], wbr[dvr], pb["indep"], *U)
    sims["基準（分けた）"] = S.simulate(qb3[dvr], course[dvr], wbr[dvr], pb["dec"], *U)
    act = actual_events(y6[dvr], course[dvr])
    p(f"## ST差の確率の信頼性（{len(dvr):,} レース、シミュレーション {len(U[0]):,} 回。小さいほど良い：Brier・対数損失・ECE）")
    p("| 出来事 | 作り方 | 艇 | 予測の平均 | 実際の割合 | Brier | 対数損失 | ECE |")
    p("|---|---|---|---|---|---|---|---|")
    J["events"] = {}
    for ev in list(EVENTS) + ["sts_p_top", "sts_p_f"]:
        j = S.SIM_FEATURES.index(ev)
        for name, sm in sims.items():
            r = binary_scores(sm[:, :, j].ravel(), act[ev].ravel())
            J["events"][f"{ev}|{name}"] = r
            p(f"| {EV_JA[ev]} | {name} | {r['n']:,} | {r['pred']:.4f} | {r['actual']:.4f} | {r['brier']:.5f} | "
              f"{r['logloss']:.5f} | {r['ece']:.4f} |")
    p("")
    for ev in ("sts_p_in10", "sts_p_c1_10", "sts_p_top"):
        p(f"### 区間ごとの予測と実際（{EV_JA[ev]}）")
        p("| 区間 | " + " | ".join(f"{nm}：数・予測・実際" for nm in ("モデル", "モデル（独立）", "基準")) + " |")
        p("|---|---|---|---|")
        rels = {nm: {r["from"]: r for r in J["events"][f"{ev}|{nm}"]["rel"]} for nm in ("モデル", "モデル（独立）", "基準")}
        for b in BINS[:-1]:
            cells = []
            for nm in rels:
                r = rels[nm].get(float(b))
                cells.append(f"{r['n']:,}・{r['pred']:.3f}・{r['actual']:.3f}" if r else "-")
            if any(c != "-" for c in cells):
                p(f"| {b:.2f}〜 | " + " | ".join(cells) + " |")
        p("")
    er = sims["モデル"][:, :, S.SIM_FEATURES.index("sts_e_rank")].ravel()
    ar = act["rank"].ravel()
    m = ~np.isnan(ar)
    erb = sims["基準"][:, :, S.SIM_FEATURES.index("sts_e_rank")].ravel()
    J["rank_corr"] = {"model": float(np.corrcoef(er[m], ar[m])[0, 1]), "base": float(np.corrcoef(erb[m], ar[m])[0, 1])}
    p(f"- 予測ST順位の期待値と実際のST順位の相関：モデル {J['rank_corr']['model']:.3f}、基準 {J['rank_corr']['base']:.3f}")
    p(f"- シミュレーションの時間：{len(dvr):,} レースで {t_sim:.0f}秒（1レース {t_sim / len(dvr) * 1000:.2f}ミリ秒）")
    J["sim_seconds_dev"] = t_sim
    (X.OUT / "st_unit.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (X.OUT / "st_unit.json").write_text(json.dumps(J, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))
