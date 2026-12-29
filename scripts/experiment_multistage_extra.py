"""実験（2026-12-21）多段モデル：追加の確認。
(1) ECE（確率の信頼性のずれ）の差 D−A・B−A の日単位ブートストラップ95%区間（種42、200回）と、2連複の区間ごとの 実際÷予測
(2) 1日分の予測の時間（開発期間の1日。B は追加の特徴量（過去の回数・位置の表）の作成も含めて測る）
出力: models/experiments/multistage/extra.log
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import lightgbm as lgb  # noqa: E402
from boatrace import evaluation as EV, multistage as MS, stage  # noqa: E402
import experiment_multistage as E  # noqa: E402
from experiment_multistage_eval import all_types, mix  # noqa: E402

L = []


def p(m=""):
    L.append(m)
    print(m, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df = pd.read_pickle(E.FEAT_PKL)
    win, tech, order, _ = MS.labels(df, df["res_technique"])
    sp = E.split(df)
    dv = sp["dev"]
    days = df["race_date"].to_numpy()[::6][dv]
    A = pickle.load(open(E.OUT / "resA_s42.pkl", "rb"))
    B = pickle.load(open(E.OUT / "resB_s42.pkl", "rb"))
    w = 0.45
    P = {"A": all_types(A["tri"]), "B": all_types(B["tri"]), "D": all_types(mix(A["tri"], B["tri"], w))}
    uniq, inv = np.unique(days, return_inverse=True)
    rng = np.random.default_rng(0)
    picks = [rng.integers(0, len(uniq), len(uniq)) for _ in range(200)]
    p("## (1) ECE の差（種42、日単位ブートストラップ200回の95%区間。正＝信頼性が悪い）")
    for bt in ("nirenpuku", "sanrenpuku", "sanrentan"):
        y = EV.truth_index(order[dv], bt)
        base = {m: EV.ece(P[m][bt], y) for m in P}
        boots = {m: [] for m in ("B", "D")}
        for pk in picks:
            idx = np.concatenate([np.flatnonzero(inv == d) for d in pk]) if False else None
            cnt = np.bincount(pk, minlength=len(uniq))
            rows = np.repeat(np.arange(len(days)), cnt[inv])
            ea = EV.ece(P["A"][bt][rows], y[rows])
            for m in boots:
                boots[m].append(EV.ece(P[m][bt][rows], y[rows]) - ea)
        for m in boots:
            lo, hi = np.percentile(boots[m], [2.5, 97.5])
            p(f"- {bt} {m}−A：{base[m] - base['A']:+.5f} [{lo:+.5f}, {hi:+.5f}]（A {base['A']:.5f} → {m} {base[m]:.5f}）")
    y = EV.truth_index(order[dv], "nirenpuku")
    p("\n### 2連複の区間ごとの 実際÷予測（種42）")
    p("| 区間 | 組の数 | A | B | D |")
    p("|---|---|---|---|---|")
    rel = {m: EV.reliability(P[m]["nirenpuku"], y) for m in P}
    for r in rel["A"]:
        g = lambda m: next((f"{x['ratio']:.3f}" for x in rel[m] if x["from"] == r["from"] and x["ratio"]), "-")  # noqa: E731
        p(f"| {r['from']:.3f}〜{r['to']:.3f} | {r['n']:,} | {g('A')} | {g('B')} | {g('D')} |")

    # (2) 1日分の時間
    day = "2026-11-20"
    con = E.connect()
    k = E.load_k()
    sub = df[df["race_date"] == day].reset_index(drop=True)
    p(f"\n## (2) 1日分（{day}、{len(sub) // 6}レース）の予測の時間（特徴量の85列の作成は A・B 共通なので含めない）")
    ma = {n: lgb.Booster(model_str=(E.OUT / "models_A_s42" / f"{n}.txt").read_text(encoding="utf-8"))
          for n in ("win", "stage2", "stage3")}
    mb = {n: lgb.Booster(model_str=(E.OUT / "models_B_s42" / f"{n}.txt").read_text(encoding="utf-8"))
          for n in ("joint", "cond2", "cond3")}
    t0 = time.time()
    pw = ma["win"].predict(sub[E.FEATS]).reshape(-1, 6)
    stage.race_trifecta(ma, sub, sub[E.FEATS], pw)
    ta = time.time() - t0
    t0 = time.time()
    lo = (pd.Timestamp(day) - pd.Timedelta(days=366)).strftime("%Y-%m-%d")
    h = MS.load_history(con, lo, (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
    cn = MS.player_counts(sub[["race_date", "venue_code", "toban", "course"]], h)
    pos = MS.PosTable(h)
    t_feat = time.time() - t0
    t0 = time.time()
    R = E.build_races(sub, cn, pos, k)
    tri = E.predict_B(mb, R, k)[2]
    tb = time.time() - t0
    # 1年分だけの履歴で作った値が、全期間の履歴で作った値と同じか（窓が365日なので同じになるはず）
    full_cn = pd.read_pickle(E.COUNT_PKL).loc[df.index[df["race_date"] == day]].reset_index(drop=True)
    same = np.allclose(cn.to_numpy(float), full_cn.to_numpy(float))
    p(f"- A：モデルの計算 {ta:.2f}秒")
    p(f"- B：追加の特徴量（直近366日の履歴の読み込み・回数・位置の表）{t_feat:.2f}秒 ＋ モデルの計算 {tb:.2f}秒"
      f"（履歴を1年分に絞っても回数は全期間の履歴と一致：{same}）")
    (E.OUT / "extra.log").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
