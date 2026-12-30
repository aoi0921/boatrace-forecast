"""荒れ度のモデルと係数を作る（CLAUDE.md「荒れ度」）。

- 学習 2023-12-16〜2025-06-15 → 調整 2025-06-16〜2025-12-14（本数・ずれ直し・型の境目）→ 確かめ 2025-12-15〜2026-12-14（画面に載せる実際の割合）
- 本番用は、同じ本数で 2024-12-15〜2026-12-14 の2年で学習し直す
- 展示前用の係数は、展示の情報を抜いて（空欄は predict.fill_before_exhibition で埋めて）予測し直した確かめの期間の前半で決め、後半で確かめる
- 今の3連単の予測は「そのレースより前だけで学習したもの」を使う（--base。確かめと調整の期間だけ要る）

例: python scripts/train_roughness.py --db <データバンク> --features <features.build の表> --base <race_id と 3連単の確率>
"""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boatrace import config, features, roughness as R  # noqa: E402

PARAMS = dict(objective="binary", verbose=-1, num_threads=8, learning_rate=.04, num_leaves=15, min_data_in_leaf=300,
              feature_fraction=.4, bagging_fraction=.8, bagging_freq=1, lambda_l2=5, seed=42)


def lfit(Z, t):
    Z = np.c_[np.ones(len(Z)), Z]
    c = np.zeros(Z.shape[1])
    for _ in range(40):
        p = R.sigmoid(Z @ c)
        c += np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + 1e-6 * np.eye(len(c)), Z.T @ (t - p))
    return [float(x) for x in c]


def bands(p, y):
    """10ポイントごとの 予測の平均・実際の割合・件数（300件以上の区間だけ）。"""
    g = np.minimum((p * 10).astype(int), 9)
    return [[int(k * 10), round(float(p[g == k].mean()), 3), round(float(y[g == k].mean()), 3), int((g == k).sum())]
            for k in range(10) if (g == k).sum() >= 300]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(config.DB_PATH))
    ap.add_argument("--features", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--pre", nargs=2, required=True, help="展示の情報を抜いた予測（確かめの期間の前半・後半）")
    ap.add_argument("--pre-features", nargs=2, required=True)
    a = ap.parse_args()
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    res = pd.read_sql_query("SELECT race_id, res_technique t FROM races WHERE res_status='成立' AND race_date BETWEEN "
                            "'2023-12-16' AND '2026-12-14'", con).set_index("race_id")["t"]
    rank = pd.read_sql_query("SELECT race_id, boat_no, res_rank FROM entries WHERE res_rank IN (1,2,3)", con)
    rank = rank[~rank.duplicated(["race_id", "res_rank"], keep=False)].pivot(index="race_id", columns="res_rank", values="boat_no").dropna()
    df = pd.read_pickle(a.features)
    df = df[df["race_id"].isin(res.index) & df["race_id"].isin(rank.index)]
    df = df[df.groupby("race_id")["boat_no"].transform("size") == 6]
    cats = {c: [x.item() if hasattr(x, "item") else x for x in df[c].cat.categories] for c in R.CATS}
    ids, X, order, B = R.matrix(con, df, cats)
    ids = np.array(ids)
    day = np.array([i[:8] for i in ids])
    n = len(ids)
    nige_not = (res.loc[ids] != "逃げ").to_numpy()
    fin = rank.loc[ids][[1, 2, 3]].to_numpy(int) - 1
    pos = {tuple(q): i for i, q in enumerate(R.PERMS)}
    truth = np.array([pos[tuple(q)] for q in fin])
    z = np.load(a.base, allow_pickle=False)
    at = {k: i for i, k in enumerate(ids)}
    tri = np.full((n, 120), np.nan)
    m = np.array([at.get(str(i), -1) for i in z["ids"]])
    tri[m[m >= 0]] = z["tri"][m >= 0]
    tri /= tri.sum(1, keepdims=True)
    has = ~np.isnan(tri[:, 0])
    fit, cal, dev = day < "20250616", (day >= "20250616") & (day < "20251215") & has, (day >= "20251215") & has

    win = np.stack([tri[:, R.PERMS[:, 0] == b].sum(1) for b in range(6)], 1)
    cw = np.take_along_axis(win, order, 1)
    rk = (-win).argsort(1, kind="stable").argsort(1)
    low = rk[:, R.PERMS] >= 3
    top10 = np.sort(tri, 1)[:, -10:].sum(1)
    raw = {"out10": 1 - top10, "low1": np.where(rk >= 3, win, 0).sum(1), "low2": (tri * (low.sum(2) >= 2)).sum(1), "nige": 1 - cw[:, 0]}
    hit = (tri > tri[np.arange(n), truth][:, None]).sum(1)
    y = {"out10": hit >= 10, "low1": low[np.arange(n), truth, 0], "low2": low[np.arange(n), truth].sum(1) >= 2, "nige": nige_not}
    coef = {k: lfit(R.logit(raw[k][cal])[:, None], y[k][cal]) for k in raw}
    prob = {k: R.sigmoid(c[0] + c[1] * R.logit(raw[k])) for k, c in coef.items()}

    # 1コースが逃げない確率：今の予測からの計算 ＋ LightGBM
    ds = lgb.Dataset(X[fit], nige_not[fit], categorical_feature=R.CAT_IDX, free_raw_data=False)
    b = lgb.train(PARAMS, ds, 1500, valid_sets=[lgb.Dataset(X[cal], nige_not[cal], reference=ds)], callbacks=[lgb.early_stopping(60, verbose=False)])
    rounds = b.best_iteration
    mix = lfit(np.c_[R.logit(prob["nige"][cal]), R.logit(b.predict(X[cal]))], nige_not[cal])
    train = lambda t: lgb.train(PARAMS, lgb.Dataset(X[t], nige_not[t], categorical_feature=R.CAT_IDX), rounds)  # noqa: E731
    check = train(day < "20251215")
    meta = {"base": coef["nige"], "mix": mix}
    shown = dict(prob)
    shown["nige"] = np.full(n, np.nan)
    shown["nige"][dev] = R.not_nige(meta, tri[dev], order[dev], check.predict(X[dev]))

    # 型：境目は調整期間まで（学習期間）で決め、実際の割合は確かめの期間で数える
    past = has & (day < "20251215")
    winner_course = np.array([list(o).index(w) for o, w in zip(order, fin[:, 0])]) + 1
    t = res.loc[ids].to_numpy()
    sw = -np.sort(-win, 1)
    line = float(np.quantile(prob["low2"][past], .8))
    types = {"mix": (sw[:, 0] < .41, rk[np.arange(n), fin[:, 0]] > 0), "in": (cw[:, 0] < .40, nige_not),
             "center": (cw[:, 2] + cw[:, 3] >= .40, np.isin(winner_course, [3, 4]) & np.isin(t, ["まくり", "まくり差し"])),
             "sashi": (cw[:, 1] >= .25, (winner_course == 2) & (t == "差し")), "low": (prob["low2"] >= line, y["low2"])}
    tj = {k: {"share": round(float(f[dev].mean()), 3), "hit": round(float(v[dev & f].mean()), 3), "else": round(float(v[dev & ~f].mean()), 3)}
          for k, (f, v) in types.items()}
    q = np.quantile(prob["out10"][dev], np.linspace(0, 1, 21))
    site = {"from": "2026-12-19", "range": ["2025-12-15", "2026-12-14"], "races": int(dev.sum()),
            "coef": {k: [round(x, 5) for x in coef[k]] for k in ("out10", "low1", "low2")},
            "avg": {k: round(float(y[k][dev].mean()), 4) for k in y},
            "quantiles": [round(float(x), 4) for x in q], "high": round(float(q[16]), 4), "top": round(float(q[19]), 4),
            "low": round(float(q[4]), 4), "bands": {k: bands(shown[k][dev], y[k][dev]) for k in ("out10", "nige")},
            "low2_line": round(line, 4), "types": tj}
    # 段階ごとの実際（画面の説明用）
    o = prob["out10"]
    site["levels"] = {k: round(float(y["out10"][dev & g].mean()), 3) for k, g in
                      {"low": o < site["low"], "mid": (o >= site["low"]) & (o < site["high"]), "high": (o >= site["high"]) & (o < site["top"]), "top": o >= site["top"]}.items()}

    site["two"] = R.two_lists(tri[dev], truth[dev], o[dev], site["high"], site["top"])

    # 展示前：確かめの期間の前半で係数を決め、後半で確かめる
    label = {k: dict(zip(ids[dev], v[dev])) for k, v in y.items()}
    halves = []
    for fp, fx in zip(a.pre, a.pre_features):
        z2 = np.load(fp)
        i2, X2, o2, _ = R.matrix(con, pd.read_pickle(fx), cats)
        assert list(z2["ids"]) == i2
        keep = np.array([i in label["nige"] for i in i2])
        t2 = z2["tri"][keep] / z2["tri"][keep].sum(1, keepdims=True)
        w2 = np.stack([t2[:, R.PERMS[:, 0] == b].sum(1) for b in range(6)], 1)
        r2 = (-w2).argsort(1, kind="stable").argsort(1)
        l2 = r2[:, R.PERMS] >= 3
        yy = {k: np.array([v[i] for i, q in zip(i2, keep) if q]) for k, v in label.items()}
        # 評価の低い艇は展示前の予測で決め直す
        fin2 = fin[[at[i] for i, q in zip(i2, keep) if q]]
        tr2 = truth[[at[i] for i, q in zip(i2, keep) if q]]
        nn = np.arange(len(t2))
        yy["out10"] = (t2 > t2[nn, tr2][:, None]).sum(1) >= 10
        yy["low1"], yy["low2"] = r2[nn, fin2[:, 0]] >= 3, l2[nn, tr2].sum(1) >= 2
        z3 = {"out10": R.logit(1 - np.sort(t2, 1)[:, -10:].sum(1))[:, None], "low1": R.logit(np.where(r2 >= 3, w2, 0).sum(1))[:, None],
              "low2": R.logit((t2 * (l2.sum(2) >= 2)).sum(1))[:, None],
              "nige": np.c_[R.logit(1 - w2[nn, o2[keep][:, 0]]), R.logit(check.predict(X2[keep]))]}
        halves.append((z3, yy, t2, tr2))
    cpre = {k: lfit(halves[0][0][k], halves[0][1][k]) for k in y}
    for k in y:
        Z, t3 = halves[1][0][k], halves[1][1][k]
        p = R.sigmoid(np.c_[np.ones(len(Z)), Z] @ np.array(cpre[k]))
        old = R.sigmoid(np.c_[np.ones(len(Z)), Z] @ np.array(coef[k])) if k != "nige" else p
        print("展示前の後半", k, "予測%.3f 直さない場合%.3f 実際%.3f" % (p.mean(), old.mean(), t3.mean()), bands(p, t3), "波2・波3の割合 %.3f %.3f" % (((p >= site["high"]) & (p < site["top"])).mean(), (p >= site["top"]).mean()) if k == "out10" else "")
    site["coef_pre"] = {k: [round(x, 5) for x in cpre[k]] for k in ("out10", "low1", "low2")}
    z3, _, t2, tr2 = halves[1]
    o2 = R.sigmoid(np.c_[np.ones(len(t2)), z3["out10"]] @ np.array(cpre["out10"]))
    site["two_pre"] = R.two_lists(t2, tr2, o2, site["high"], site["top"])  # 展示前は後半だけで数える
    meta["pre"] = cpre["nige"]

    last2 = day >= "20241215"
    final = train(last2)
    bi = list(R.BOAT)
    vr = pd.Series(nige_not[last2]).groupby([int(i[9:11]) for i in ids[last2]]).mean()
    meta |= {"rounds": rounds, "train_range": ["2024-12-15", "2026-12-14"], "cats": cats,
             "venue_rate": {str(k): round(float(v), 4) for k, v in vr.items()},
             "average": {"rate": round(float(nige_not[last2].mean()), 4), "c1_win": round(float(np.nanmean(B[last2, 0, bi.index("pc_firsts_rate")])), 4),
                         "makuri": round(float(np.nanmean(np.nanmax(B[last2][:, 1:4, bi.index("tk_makuri")], 1))), 4)}}
    R.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (R.MODEL_DIR / "nige.txt").write_text(final.model_to_string(), encoding="utf-8")
    (R.MODEL_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    (config.SITE_DIR / "are.json").write_text(json.dumps(site, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(config.MODEL_DIR / "experiments" / "are" / "check_dev.npz", ids=ids[dev], **{k: shown[k][dev] for k in shown}, **{"y_" + k: y[k][dev] for k in y})
    print(json.dumps(site, ensure_ascii=False))
    print("本数", rounds, "混ぜ方", mix, "平均", meta["average"], "欠場などで除いた後のレース", n)


if __name__ == "__main__":
    main()
