"""実験（2026-12-26）順位付けの学習：リーク確認（models/experiments/rank/check.log）。"""
import gc
import sys
from datetime import datetime

import lightgbm as lgb
import numpy as np
import pandas as pd

import experiment_multistage as E
import experiment_oriten as O
import experiment_rank as R
import experiment_rank_eval as Q
from boatrace import ranker as RK, stage

LINES = []


def p(m=""):
    LINES.append(m)
    print(m, flush=True)


def booster(path):
    return lgb.Booster(model_str=path.read_text(encoding="utf-8"))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    O.low_priority()
    T = O.load(R.WORK / "table.pkl")
    day = dict(zip(T["ids"], T["day"]))
    p(f"# 順位付けの学習：リーク確認（{datetime.now():%Y-%m-%d %H:%M}）")
    bad = lambda c: c.startswith(("res_", "y_")) or c in ("toban", "race_id", "race_date")  # noqa: E731
    p("\n## (0) 材料の列に、着順・決まり手・本番の進入・本番ST が無い")
    n = Q.rd("n.json")["N"]
    for t in ("R", "RL", "RC"):
        f = booster(R.OUT / f"model{t}_s42.txt").feature_name()
        p(f"- {t}：{len(f)}列、結果に関わる列 {[c for c in f if bad(c)]}。艇の列の出どころ {RK.BOAT if t != 'RC' else '無し'}")
    f = booster(R.OUT / "modelM_s42.txt").feature_name()
    p(f"- M：{len(f)}列、結果に関わる列 {[c for c in f if bad(c)]}、今の85列と同じ {f == E.FEATS}")
    p(f"- コースは展示の進入（無ければ艇番）。読んだレースの最終日 {T['day'].max()}（2026-12-18 以降は読んでいない {T['day'].max() < '2026-12-18'}）")
    p("\n## (a) 土台：区切りごとの学習の最終日が、始まりより前か。オリジナル展示の実験で作った4場の土台とも照合")
    for k in "AB":
        for a, b in R.BLOCKS:
            x = O.load(R.WORK / f"base{k}_{a}.pkl")
            dd = [day[r] for r in x["ids"]]
            o = O.load(O.WORK / f"{'base' if k == 'A' else 'baseB'}_{a}.pkl")
            row = {r: i for i, r in enumerate(x["ids"])}
            df = np.abs(x["tri"][[row[r] for r in o["ids"]]] - o["tri"]).max()
            p(f"- {k} {a}〜{b}：学習の最終日 {x['train_last']}（前 {x['train_last'] < a}）、予測 {min(dd)}〜{max(dd)} {len(dd):,}レース、4場の保存との差の最大 {df:.1e}")
    tr = R.train_data(T, "inner")["ix"]
    p(f"- 設定期間の評価に使った上乗せの学習行：{T['day'][tr].min()}〜{T['day'][tr].max()}")
    tr = R.train_data(T, "full")["ix"]
    p(f"- 開発期間の評価に使った上乗せの学習行：{T['day'][tr].min()}〜{T['day'][tr].max()}")
    gc.collect()
    # (b) 着順などを消した表から、土台の A・B も含めて最初から予測し直す
    pick = np.sort(np.random.default_rng(7).choice(np.flatnonzero(T["day"] >= E.V_START.isoformat()), 300, replace=False))
    rows = E.rows_of(pick)
    df = pd.read_pickle(E.FEAT_PKL).iloc[rows].reset_index(drop=True)
    for c in ("res_rank", "y_win", "y_top2"):
        df[c] = np.nan
    df["res_technique"] = None
    cn = pd.read_pickle(E.COUNT_PKL).iloc[rows].reset_index(drop=True)
    gc.collect()
    k = E.load_k()
    Rb = E.build_races(df, cn, O.load(E.POS_PKL), k)
    a_, b_ = E.OUT / "models_A_s42", E.OUT / "models_B_s42"
    A = O.tri_A(*(booster(a_ / f"{x}.txt") for x in ("win", "stage2", "stage3")), df, E.FEATS)
    B = E.predict_B({x: booster(b_ / f"{x}.txt") for x in ("joint", "cond2", "cond3")}, Rb, k, threads=R.THREADS)[2].astype(np.float32)
    D = O.mix(A, B, R.W).astype(np.float32)
    X = np.stack([pd.to_numeric(df[c]).to_numpy(np.float32) for c in RK.BOAT], 1).reshape(-1, 6, len(RK.BOAT))
    d = {"D": D, "A": A, "B": B, "X": X, "venue": pd.to_numeric(df["venue_code"].astype(str)).to_numpy(np.float32)[::6]}
    ids = O.load(E.OUT / "resA_s42.pkl")["ids"]
    row = {r: i for i, r in enumerate(ids)}
    ix = [row[r] for r in T["ids"][pick]]
    p("\n## (b) 着順・決まり手を消した表から、開発期間の300レースを土台（A・B）から予測し直し（種42）")
    p(f"- 土台の D：差の最大 {np.abs(D - Q.pred('D', 'full')[42][ix]).max():.1e}")
    for t in ("R", "RL", "RC"):
        r = O.load(R.OUT / f"res{t}{n}_full_s42.pkl")
        top, s = RK.scores(booster(R.OUT / f"model{t}_s42.txt"), d, n, t != "RC", threads=R.THREADS)
        new = RK.rebuild(D, top, s, r["tau"])
        p(f"- {t}：差の最大 {np.abs(new - r['tri'][ix]).max():.1e}、予測1位の不一致 {(new.argmax(1) != r['tri'][ix].argmax(1)).sum()}")
    m = Q.rd("m.json")
    new = O.mix(R.link(booster(R.OUT / "modelM_s42.txt"), df, A), D, m["m"]["42"])
    old = Q.pred("M", "full")[42][ix]
    p(f"- M：差の最大 {np.abs(new - old).max():.1e}、予測1位の不一致 {(new.argmax(1) != old.argmax(1)).sum()}")
    p("\n## (c) 設定選びに開発期間を使っていない（保存時刻）")
    tm = lambda f_: datetime.fromtimestamp(f_.stat().st_mtime)  # noqa: E731
    full = sorted(R.OUT.glob("res*_full_s*.pkl"), key=tm)
    p(f"- 選択に使った期間 {Q.rd('select.json')['period']}。plan.md の後に最初の土台 {tm(min(R.WORK.glob('base*.pkl'), key=tm)):%H:%M:%S}、"
      f"n.json {tm(R.OUT / 'n.json'):%H:%M:%S}、m.json {tm(R.OUT / 'm.json'):%H:%M:%S}、select.json {tm(R.OUT / 'select.json'):%H:%M:%S}、"
      f"開発期間の最初の予測 {full[0].name} {tm(full[0]):%H:%M:%S}（選択のほうが前 {tm(R.OUT / 'select.json') < tm(full[0])}）")
    o = O.load(O.OUT / "pred_D_none.pkl")
    P = np.stack(list(Q.pred("D", "full").values()))[:, [row[r] for r in o["ids"]]]
    p(f"- 基準の D：前の実験の pred_D_none.pkl（4場）との差の最大 {np.abs(P - o['tri']).max():.1e}")
    q, D0 = Q.pred("R", "full")[42], Q.pred("D", "full")[42]
    out = np.ones(q.shape, bool)
    np.put_along_axis(out, RK.top_n(D0, n), False, 1)
    p(f"- 確率の合計のずれの最大（R・種42） {np.abs(q.sum(1) - 1).max():.1e}、上位{n}組の外の確率の D との差の最大 {np.abs(q - D0)[out].max():.1e}")
    (R.OUT / "check.log").write_text("\n".join(LINES) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
