"""実験（2026-12-26）：RL（lambdarank）が本数1で止まった理由の確認。設定期間だけ・種42。案の追加や選び直しには使わない。"""
import sys

import lightgbm as lgb
import numpy as np

import experiment_rank as R
from boatrace import ranker as RK

sys.stdout.reconfigure(encoding="utf-8")
R.O.low_priority()
T = R.load(R.WORK / "table.pkl")
tr, ev = R.train_data(T, "inner"), R.eval_data(T, "inner", 42)
dt, _, _ = RK.dataset(tr, 40, True, group=True)
dv, n, _ = RK.dataset(ev, 40, True, ref=dt, group=True)
lab, ini = dv.get_label().reshape(-1, 40), dv.get_init_score().reshape(-1, 40)
print("正解は各組に1つ:", (lab.sum(1) == 1).all(), "／出発点の1位の的中（上位40組に正解が入るレース）", round(float(lab[:, 0].mean()), 5),
      "／出発点が大きい順に並ぶ:", bool((np.diff(ini, axis=1) <= 0).all()))
h = {}
p = dict(RK.PARAMS, seed=42, num_threads=8, objective="lambdarank", lambdarank_truncation_level=3, metric="ndcg", eval_at=[1, 3], bagging_by_query=True)
b = lgb.train(p, dt, 200, valid_sets=[dt, dv], valid_names=["学習", "設定"], callbacks=[lgb.record_evaluation(h)])
for s in h:
    for m in h[s]:
        print(s, m, {i + 1: round(h[s][m][i], 5) for i in (0, 1, 4, 9, 19, 49, 99, 199)})
top, _ = RK.scores(b, ev, 40, rounds=1)
for it in (1, 10, 50, 200):
    _, s = RK.scores(b, ev, 40, rounds=it)
    f = s - np.log(np.clip(np.take_along_axis(ev["D"], top, 1), 1e-9, None))
    print("本数", it, "上乗せの幅（レース内の標準偏差の平均）", round(float(f.std(1).mean()), 4))

print("\n内部の学習側の点数と、予測し直した点数の照合（100本）")
okr = np.flatnonzero((RK.top_n(tr["D"], 40) == tr["y"][:, None]).any(1))
sub = {k: (v[okr] if len(v) == len(tr["y"]) else v) for k, v in tr.items()}
for name, ch in (("行の抽出をレース単位（元の設定）", {}), ("行の抽出なし", {"bagging_freq": 0, "bagging_fraction": 1.0, "bagging_by_query": False}),
                 ("行の抽出を行単位", {"bagging_by_query": False})):
    h = {}
    b = lgb.train(dict(p, **ch), dt, 100, valid_sets=[dt, dv], valid_names=["学習", "設定"], callbacks=[lgb.record_evaluation(h)])
    out = {}
    for w, d in (("学習", sub), ("設定", ev)):
        top, s = RK.scores(b, d, 40)
        ok = (top == d["y"][:, None]).any(1)
        out[w] = round(float((top[np.arange(len(top)), s.argmax(1)] == d["y"])[ok].mean()), 5)
    print(name, "｜内部の NDCG@1", {w: [round(float(h[w]["ndcg@1"][i]), 5) for i in (0, 9, 99)] for w in h}, "｜予測し直した1位の的中（100本）", out)
