"""実験（2026-12-15）：大村。その3：案 D2（大村の1コースを含む2連複の組に係数）の追加の確認（experiment_omura_eval.py の後）。

  (1) D2g：全場共通の1コース係数（前半の全場で決める）と、大村だけの D2 を比べる（大村だけの補正が要るのか）
  (2) 推奨：件数を base と同じにそろえた的中率／D2 の確率で大村だけのしきい値（前半で決める）
  (3) 月ごとの安定性：大村の1コース艇の2着以内の「実際−予測」と、月ごとに当てはめた係数（診断のためだけ。
      後半の月の値は選択には使っていない）
  (4) 検証より前の期間（2025-06-09〜2025-12-07＝学習の内側検証。内側モデルは 2025-06-08 までで学習）でも
      同じずれと同じ向きの係数になるか
値の選択はすべて前半（〜2026-05-06）だけで行う。ランダム分割なし。出力：models/experiments/omura/extra.md
"""
import pickle
import sqlite3
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from boatrace import adjust, combos, config  # noqa: E402
import experiment_omura_eval as E  # noqa: E402
from experiment_omura import A_END, FEAT_PKL, INNER_START, OMURA, OUT, T, V_START  # noqa: E402
from train_model import payouts  # noqa: E402

L = []


def out(m=""):
    L.append(m)
    print(m, flush=True)


def d2_params(e, b, venues):
    return {"c2": {"win": {}, "pair": {str(v): e for v in venues}}, "c1": {"a": 1.0, "b": b}}


def fit_e(df, pair_raw, b):
    """1コースの艇を含む2連複の組の係数 e（adjust.apply と同じ順：係数→pair^b）。"""
    y = adjust.outcomes(df)
    m1 = adjust.course1_mask(df).astype(float)
    ok = y["pair"] >= 0
    return adjust._golden(lambda s: adjust.nll(adjust.power(adjust._norm(pair_raw[ok] * adjust.pair_factor(s * m1[ok])), b),
                                               y["pair"][ok]), -2, 2)


def top2_gap(df, pair):
    """1コース艇の2着以内：予測（2連複の確率から）と実際の平均。"""
    c1 = adjust.course1_mask(df)
    top2 = np.zeros((len(pair), 6))
    for k, (i, j) in enumerate(combos.PAIRS):
        top2[:, i] += pair[:, k]
        top2[:, j] += pair[:, k]
    rk = df["res_rank"].to_numpy().reshape(-1, 6)
    ok = c1 & ~np.isnan(rk.astype(float)).all(1, keepdims=True)
    return top2[ok].mean(), np.isin(rk, [1, 2])[ok].mean(), int(ok.sum())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    with open(OUT / "res_base.pkl", "rb") as f:
        base = pickle.load(f)
    b = base["adjust"]["c1"]["b"]
    full = pd.read_pickle(FEAT_PKL)
    df = full[full["race_date"] >= V_START.isoformat()][E.COLS].reset_index(drop=True)
    rid = df["race_id"].to_numpy().reshape(-1, 6)[:, 0]
    assert (rid == base["race_id"]).all()
    date_ = df["race_date"].to_numpy().reshape(-1, 6)[:, 0]
    venue = df["venue_code"].to_numpy().reshape(-1, 6)[:, 0].astype(int)
    om, early, late = venue == OMURA, date_ <= E.FIT_END, date_ >= E.EVAL_START
    pays = {bt: payouts(con, V_START.isoformat(), T.isoformat(), nm) for bt, (nm, _) in combos.BET_TYPES.items()}
    mask = {bt: np.array([[lab in pays[bt].get(r, {}) for lab in E.LABELS[bt]] for r in rid]) for bt in E.LABELS}
    raw = E.raw_pair(base, base["pw"])
    rows6 = lambda m: np.repeat(m, 6)  # noqa: E731
    rng = np.random.default_rng(1)

    # (1) 係数を決める（前半だけ）
    e_g = fit_e(df[rows6(early)], raw[early], b)
    e_o = fit_e(df[rows6(om & early)], raw[om & early], b)
    out(f"# 大村 D2 の追加の確認\n\n前半で決めた係数（b={b} は固定）：全場共通 e_g={e_g:+.3f} ／ 大村だけ e={e_o:+.3f}\n")
    sb = E.score(E.probs(base, df, np.ones(len(rid), bool)), mask)
    allv = sorted(set(venue))
    cand = {"D2（大村だけ）": d2_params(e_o, b, [OMURA]), "D2g（全場共通）": d2_params(e_g, b, allv)}
    sc = {n: E.score(E.probs(base, df, np.ones(len(rid), bool), adj=p), mask) for n, p in cand.items()}
    out("## (1) 後半の対数損失の差（案−base、日単位ブートストラップ95%区間）\n| 案 | 範囲 | 2連複 | 95%区間 | 3連複 | 3連単 |\n|---|---|---|---|---|---|")
    for n, s in sc.items():
        for lab, m in (("大村", om & late), ("大村以外", ~om & late)):
            d = {bt: s[bt]["loss"][m & s[bt]["has"]] - sb[bt]["loss"][m & s[bt]["has"]] for bt in E.LABELS}
            ci = E.boot(date_[m & s["nirenpuku"]["has"]], d["nirenpuku"], rng)
            out(f"| {n} | {lab} | {d['nirenpuku'].mean():+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                f"{d['sanrenpuku'].mean():+.4f} | {d['sanrentan'].mean():+.4f} |")
    s_g = sc["D2g（全場共通）"]["nirenpuku"]
    k = ~om & late & s_g["has"]
    dv = pd.Series(s_g["loss"][k] - sb["nirenpuku"]["loss"][k]).groupby(venue[k]).mean()
    out(f"\nD2g：大村以外の23場のうち後半の2連複の対数損失が悪化した場 {(dv > 0).sum()}場（最悪 {dv.idxmax()}場 {dv.max():+.4f}）\n")

    # (2) 推奨
    s2 = sc["D2（大村だけ）"]["nirenpuku"]
    x0 = sb["nirenpuku"]
    ol = om & late & x0["has"]
    n0 = int((x0["maxp"][ol] >= base["threshold"]["nirenpuku"]).sum())
    top = np.argsort(-s2["maxp"][ol])[:n0]
    out(f"## (2) 推奨（後半・大村・2連複）\n- base：{n0}件・的中 {x0['hit'][ol][x0['maxp'][ol] >= base['threshold']['nirenpuku']].mean():.1%}")
    out(f"- D2 で同じ件数（確率の高い順に {n0}件）：的中 {s2['hit'][ol][top].mean():.1%}")
    oe = om & early & s2["has"]
    target = E.summ(sb, base["threshold"], early)["nirenpuku"]["rec_hit"]
    th = E.pick_th(s2["maxp"][oe], s2["hit"][oe], target)
    share_e = (s2["maxp"][oe] >= th).mean()
    sel = ol & (s2["maxp"] >= th)
    ci = E.boot(date_[sel], s2["hit"][sel].astype(float), rng)
    out(f"- D2 の確率で大村だけのしきい値（前半で、推奨の的中が全場の前半 {target:.1%} 以上になる最小値）＝{th}"
        f"（前半の推奨割合 {share_e:.1%}）→ 後半 {sel.sum()}件（{sel.sum() / ol.sum():.1%}）・的中 {s2['hit'][sel].mean():.1%} [{ci[0]:.1%}, {ci[1]:.1%}]")
    sel0 = ol & (s2["maxp"] >= base["threshold"]["nirenpuku"])
    out(f"- D2 の確率で全場のしきい値 {base['threshold']['nirenpuku']} のまま：{sel0.sum()}件（{sel0.sum() / ol.sum():.1%}）・的中 {s2['hit'][sel0].mean():.1%}\n")

    # (3) 月ごと
    out("## (3) 月ごと（大村、base の確率。係数は月ごとに当てはめた診断用の値）\n| 月 | 1コース艇 | 2着以内 予測 | 実際 | 差 | 月ごとの e | D2(前半の e) の2連複の対数損失の差 |\n|---|---|---|---|---|---|---|")
    pb = E.probs(base, df, np.ones(len(rid), bool))["nirenpuku"]
    month = pd.Series(date_).str[:7].to_numpy()
    for mo in sorted(set(month[om])):
        m = om & (month == mo)
        p, a, n = top2_gap(df[rows6(m)], pb[m])
        e_m = fit_e(df[rows6(m)], raw[m], b)
        k = m & s2["has"]
        out(f"| {mo} | {n} | {p:.1%} | {a:.1%} | {a - p:+.1%} | {e_m:+.2f} | {(s2['loss'][k] - x0['loss'][k]).mean():+.4f} |")

    # (4) 検証より前の期間：内側モデル（2025-06-08 まで学習）で 2025-06-09〜2025-12-07 を予測
    bm = base["base_models"]
    pre = full[(full["race_date"] >= INNER_START.isoformat()) & (full["race_date"] <= A_END.isoformat())].reset_index(drop=True)
    feats = base["feats"]
    q = lgb.Booster(model_str=bm["top2_i"]).predict(pre[feats]).reshape(-1, 6)
    pw = lgb.Booster(model_str=bm["win_i"]).predict(pre[feats]).reshape(-1, 6)
    praw = combos.pair_from_top2(q) if bm["method"] == "top2" else combos.pair_from_win(pw)
    pv = pre["venue_code"].astype(int).to_numpy().reshape(-1, 6)[:, 0]
    po = pv == OMURA
    out(f"\n## (4) 検証より前の期間 {INNER_START}〜{A_END}（内側モデル、学習外。大村 {po.sum()}レース）")
    for lab, m in (("大村", po), ("全場", np.ones(len(pv), bool))):
        p, a, n = top2_gap(pre[rows6(m)], adjust.power(praw[m], b))
        out(f"- {lab}：1コース艇の2着以内 予測 {p:.1%}・実際 {a:.1%}・差 {a - p:+.1%}（{n}艇）／この期間で当てはめた e={fit_e(pre[rows6(m)], praw[m], b):+.3f}")
    # 前半で決めた D2 をこの期間に当てた場合の対数損失の差（大村）
    y = adjust.outcomes(pre[rows6(po)])
    m1 = adjust.course1_mask(pre[rows6(po)]).astype(float)
    p0 = adjust.power(praw[po], b)
    p1 = adjust.power(adjust._norm(praw[po] * adjust.pair_factor(e_o * m1)), b)
    out(f"- 前半で決めた e={e_o:+.3f} をこの期間の大村に当てると 2連複の対数損失 {adjust.nll(p0, y['pair']):.4f} → {adjust.nll(p1, y['pair']):.4f}"
        f"（参考：この期間はモデルの設定を決めた期間なので b=1.34 もこの期間で決めた値）")
    (OUT / "extra.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
