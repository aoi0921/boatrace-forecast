"""進入の上限の評価（2026-12-26）。experiment_entry_limit.py の結果を、展示の進入のまま（今まで）と同じレースで比べる。"""
import json
import pickle
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "models" / "experiments"
DB = r"C:\Users\USER\AppData\Local\Temp\claude\s\166112368231\scratchpad\multistage\boatrace_copy.db"
W = 0.45                                          # D の混合の重み（前と同じ）
sys.stdout.reconfigure(encoding="utf-8")


def load(p):
    with open(p, "rb") as f:
        return pickle.load(f)


base = load(EXP / "rank" / "pred_D.pkl")
ids, truth, seeds = [str(x) for x in base["ids"]], np.array(base["truth_index"]), list(base["seeds"])
days = np.array([str(x)[:10] for x in base["race_date"]], dtype="U10")
ok = truth >= 0
t = truth[ok]
u, day = np.unique(days[ok], return_inverse=True)
draw = np.random.default_rng(5).integers(0, len(u), (2000, len(u)))


def score(p):
    q = p[np.arange(len(t)), t]
    rk = (p > q[:, None]).sum(1)
    return np.stack([-np.log(q.astype(float)), (rk == 0) * 100.0, (rk < 10) * 100.0])


def ci(d, m=None):
    m = np.ones(len(d), bool) if m is None else m
    s, n = np.bincount(day[m], d[m], len(u)), np.bincount(day[m], minlength=len(u))
    z = s[draw].sum(1) / np.maximum(n[draw].sum(1), 1)
    return [float(x) for x in (d[m].mean(), *np.percentile(z, [2.5, 97.5]))]


S = {("D", "展示"): np.array([score(base["tri"][s][ok]) for s in range(3)])}
del base
a = load(EXP / "rank" / "pred_A.pkl")
S[("A", "展示")] = np.array([score(a["tri"][s][ok]) for s in range(3)])
del a
A2, D2, tie = [], [], []
for s in seeds:
    ra, rb, old = (load(EXP / d / f"res{k}_s{s}.pkl") for d, k in (("entry", "A"), ("entry", "B"), ("multistage", "A")))
    assert [str(x) for x in ra["ids"]] == ids == [str(x) for x in rb["ids"]] == [str(x) for x in old["ids"]], "レースの並びが違う"
    A2.append(score(ra["tri"][ok]))
    tie.append(np.abs(score(old["tri"][ok])[0] - S[("A", "展示")][len(tie)][0]).max())
    m = W * np.log(np.maximum(ra["tri"][ok], 1e-12)) + (1 - W) * np.log(np.maximum(rb["tri"][ok], 1e-12))
    m = np.exp(m)
    D2.append(score(m / m.sum(1, keepdims=True)))
S[("A", "本番")], S[("D", "本番")] = np.array(A2), np.array(D2)
print("組の並びの確認（今までの A と同じ計算になるか）差の最大", f"{max(tie):.1e}")

con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
ch = {str(r): (c, c1) for r, c, c1 in con.execute(
    "select race_id, max(res_course <> coalesce(bi_exhibit_course, boat_no)), "
    "max(res_course = 1 and coalesce(bi_exhibit_course, boat_no) <> 1) from entries where race_id >= '20251215' "
    "group by race_id having count(distinct case when res_course between 1 and 6 then res_course end) = 6")}
c = np.array([ch.get(i, (0, 0))[0] for i in ids])[ok] == 1
c1 = np.array([ch.get(i, (0, 0))[1] for i in ids])[ok] == 1
out = {}
for k in "AD":
    x, y = S[(k, "展示")].mean(0), S[(k, "本番")].mean(0)
    for name, m in (("全部", None), ("進入が違った", c), ("進入が同じ", ~c), ("1コースの艇が違った", c1)):
        mm = np.ones(len(t), bool) if m is None else m
        for j, h in enumerate(("対数損失", "予測1位", "上位10組")):
            r = {"n": int(mm.sum()), "展示": float(x[j][mm].mean()), "本番": float(y[j][mm].mean()), "差": ci(y[j] - x[j], m)}
            out[f"{k}|{name}|{h}"] = r
            print(k, name, r["n"], h, f"{r['展示']:.4f} → {r['本番']:.4f}", "差 {:+.4f} [{:+.4f}, {:+.4f}]".format(*r["差"]))
    d = (S[(k, "本番")] - S[(k, "展示")])[:, 1].mean(1)
    print(k, "種ごとの予測1位の差", d.round(3))
(EXP / "entry" / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
