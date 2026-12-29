"""実験（2026-12-26）：順位付けの学習（1〜3着の並び全体。CLAUDE.md「予測の改良の進め方」の段階7）。

比べ方は models/experiments/rank/plan.md（学習の前に記入）。並べ直しの本体は src/boatrace/ranker.py。
基準 D＝保存済みの A・B の混合 0.45:0.55。本番のデータバンク・モデル・サイトは触らない。

実行（.venv/Scripts/python.exe）。済んだものは飛ばすので、止まっても同じ命令で続きから動く：
  scripts/experiment_rank.py table                … 材料の表（着順は正解づくりだけに使う）
  scripts/experiment_rank.py baseA ／ baseB       … 3か月ごと、その前だけで学習した土台（全24場）
  scripts/experiment_rank.py innerR               … R の設定期間（N=10・20・40、種3つ）→ N を決める（n.json）
  scripts/experiment_rank.py innerRL ／ innerRC   … RL・対照 RC の設定期間
  scripts/experiment_rank.py innerM               … M の設定期間（SM・PL）
  scripts/experiment_rank_eval.py select          … 設定期間だけで主な案を選ぶ（select.json）
  scripts/experiment_rank.py fullR ／ fullRL ／ fullRC ／ fullM … 全学習期間で学び直して開発期間を予測
  scripts/experiment_rank_eval.py ／ scripts/experiment_rank_check.py … 評価とリーク確認
"""
import ctypes
import ctypes.wintypes as wt
import gc
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import experiment_oriten as O
import experiment_multistage as E
import train_model as TM
from boatrace import evaluation as EV, features, joint, multistage as MS, ranker as RK, stage

WORK = O.WORK.parent / "rank"
OUT = O.ROOT / "models" / "experiments" / "rank"
SEEDS, THREADS, W = (42, 1, 2), 8, 0.45
NS = (10, 20, 40)
TAUS = np.round(np.arange(0.30, 2.001, 0.05), 2)
MS_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
log, dump, load, BLOCKS = E.log, O.dump, O.load, O.BLOCKS


def peak_mb() -> float:
    class C(ctypes.Structure):
        _fields_ = [("cb", wt.DWORD), ("pf", wt.DWORD)] + [(x, ctypes.c_size_t) for x in
                    ("peak", "ws", "a", "b", "c", "d", "page", "peakpage")]
    c = C()
    c.cb = ctypes.sizeof(c)
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.byref(c), c.cb)
    return c.peakpage / 2**20


def logloss(tri, y) -> float:
    ok = np.flatnonzero(y >= 0)
    return float(-np.log(np.clip(np.asarray(tri[ok, y[ok]], float), 1e-12, None)).mean())


# ---------------------------------------------------------------- 材料
def cmd_table() -> None:
    df = pd.read_pickle(E.FEAT_PKL)
    _, _, order, _ = MS.labels(df, df["res_technique"])
    X = np.stack([pd.to_numeric(df[c]).to_numpy(np.float32) for c in RK.BOAT], 1).reshape(-1, 6, len(RK.BOAT))
    v = pd.to_numeric(df["venue_code"].astype(str)).to_numpy(np.float32)[::6]
    dump({"ids": df["race_id"].to_numpy()[::6], "day": df["race_date"].to_numpy()[::6], "X": X, "venue": v,
          "grade": df["grade"].astype(str).to_numpy()[::6], "order": order, "y": EV.truth_index(order, "sanrentan")},
         WORK / "table.pkl")
    log(f"表 {len(X):,}レース、{df['race_date'].min()}〜{df['race_date'].max()}")


def cmd_base(kind: str) -> None:
    todo = [(a, b) for a, b in BLOCKS if not (WORK / f"base{kind}_{a}.pkl").exists()]
    if not todo:
        return log(f"土台 {kind}：済み")
    it = load(E.OUT / f"res{kind}_s42.pkl")["iterations"]
    TM.PARAMS.update(seed=42, num_threads=THREADS)
    features.FEATURES = E.FEATS                      # 実行中だけ差し替え（ファイルは変えない）
    df = pd.read_pickle(E.FEAT_PKL)
    d, ids = df["race_date"].to_numpy()[::6], df["race_id"].to_numpy()[::6]
    if kind == "B":
        k = E.load_k()
        win, tech, order, _ = MS.labels(df, df["res_technique"])
        R = E.build_races(df, pd.read_pickle(E.COUNT_PKL), load(E.POS_PKL), k)
        del df
        gc.collect()
    for a, b in todo:
        t0 = time.time()
        tr, ev = np.flatnonzero(d < a), np.flatnonzero((d >= a) & (d <= b))
        if kind == "A":
            t = df.iloc[E.rows_of(tr)].reset_index(drop=True)
            mw = TM.fit(t, "y_win", rounds=it["win"])
            m2, m3 = (stage.fit(t, E.FEATS, E.CATS, TM.PARAMS, s, rounds=it[f"stage{s}"]) for s in (2, 3))
            del t
            gc.collect()
            tri = O.tri_A(mw, m2, m3, df.iloc[E.rows_of(ev)].reset_index(drop=True), E.FEATS)
        else:
            m = {"joint": E.fit_joint(R, win, tech, tr, dict(TM.PARAMS), rounds=it["joint"])}
            for s in (2, 3):
                m[f"cond{s}"] = E.fit_cond(R, win, tech, order, tr, s, k[f"pos{s}"], dict(TM.PARAMS), rounds=it[f"cond{s}"])
            tri = np.concatenate([E.predict_B(m, R.subset(q), k, threads=THREADS)[2].astype(np.float32)
                                  for q in np.array_split(ev, 3)])
            del m
        dump({"ids": ids[ev], "tri": tri, "train_last": d[tr].max(), "block": (a, b)}, WORK / f"base{kind}_{a}.pkl")
        log(f"土台 {kind} {a}〜{b}：学習の最終日 {d[tr].max()}、{len(ev):,}レース（{time.time() - t0:.0f}秒、最大メモリ {peak_mb():.0f}MB）")
        gc.collect()


def pack(T, ids, A, B, D=None) -> dict:
    row = {r: n for n, r in enumerate(T["ids"])}
    ix = np.array([row[r] for r in ids])
    return {"D": O.mix(A, B, W).astype(np.float32) if D is None else D, "A": np.asarray(A, np.float32), "B": np.asarray(B, np.float32),
            "X": T["X"][ix], "venue": T["venue"][ix], "y": T["y"][ix], "ix": ix}


def train_data(T, which: str) -> dict:
    n = 4 if which == "inner" else 6
    a, b = ([load(WORK / f"base{k}_{s}.pkl") for s, _ in BLOCKS[:n]] for k in "AB")
    assert all((x["ids"] == y["ids"]).all() for x, y in zip(a, b))
    return pack(T, *(np.concatenate(x) for x in ([q["ids"] for q in a], [q["tri"] for q in a], [q["tri"] for q in b])))


def eval_data(T, which: str, seed: int) -> dict:
    ra, rb = (load(E.OUT / f"res{k}_s{seed}.pkl") for k in "AB")
    i, t = ("ids_inner", "tri_inner") if which == "inner" else ("ids", "tri")
    assert (ra[i] == rb[i]).all()
    return pack(T, ra[i], ra[t], rb[t])


# ---------------------------------------------------------------- R・RL・RC
def run_rank(tag: str, which: str) -> None:
    kind, boats = ("lambda" if tag == "RL" else "softmax"), tag != "RC"
    ns = NS if (tag, which) == ("R", "inner") else (json.loads((OUT / "n.json").read_text(encoding="utf-8"))["N"],)
    jobs = [(n, s) for n in ns for s in SEEDS if not (OUT / f"res{tag}{n}_{which}_s{s}.pkl").exists()]
    if jobs:
        T = load(WORK / "table.pkl")
        tr = train_data(T, which)
    for n, s in jobs:
        t0 = time.time()
        ev = eval_data(T, which, s)
        if which == "inner":
            b, info = RK.fit(tr, n, s, kind, boats, valid=ev, threads=THREADS)
            it = b.best_iteration
        else:
            r0 = load(OUT / f"res{tag}{n}_inner_s{s}.pkl")
            it = r0["iters"]
            b, info = RK.fit(tr, n, s, kind, boats, rounds=it, threads=THREADS)
        top, sc = RK.scores(b, ev, n, boats, rounds=it, threads=THREADS)
        tau = 1.0
        if tag == "RL":
            tau = min(TAUS, key=lambda t: logloss(RK.rebuild(ev["D"], top, sc, t), ev["y"])) if which == "inner" else r0["tau"]
        tri = RK.rebuild(ev["D"], top, sc, tau)
        imp = pd.Series(b.feature_importance("gain", iteration=it), index=b.feature_name())
        dump({"ids": T["ids"][ev["ix"]], "tri": tri, "iters": it, "tau": float(tau), "N": n, "importance": imp, "seed": s, **info},
             OUT / f"res{tag}{n}_{which}_s{s}.pkl")
        if which == "full" and s == 42:
            (OUT / f"model{tag}_s42.txt").write_text(b.model_to_string(num_iteration=it), encoding="utf-8")
        m = f"、対数損失 D {logloss(ev['D'], ev['y']):.5f} → {logloss(tri, ev['y']):.5f}" if which == "inner" else ""
        log(f"{tag}{n} {which} 種{s}：本数 {it}、温度 {tau}、学習 {info['n_train']:,}レース・表 {info['bytes'] / 2**20:.0f}MB{m}"
            f"（{time.time() - t0:.0f}秒、最大メモリ {peak_mb():.0f}MB）")
        del ev, b
        gc.collect()
    if (tag, which) == ("R", "inner"):
        T = load(WORK / "table.pkl")
        row = {r: i for i, r in enumerate(T["ids"])}
        ll = {n: [] for n in NS}
        for n in NS:
            for s in SEEDS:
                r = load(OUT / f"resR{n}_inner_s{s}.pkl")
                ll[n].append(logloss(r["tri"], T["y"][[row[q] for q in r["ids"]]]))
        best = min(NS, key=lambda n: np.mean(ll[n]))
        (OUT / "n.json").write_text(json.dumps({"N": best, "inner_logloss": ll, "period": [BLOCKS[4][0], BLOCKS[5][1]]}), encoding="utf-8")
        log(f"N={best}（設定期間の対数損失 { {n: round(float(np.mean(v)), 5) for n, v in ll.items()} }）")


# ---------------------------------------------------------------- M
def fit_win(tr, kind, seed, va=None, rounds=3000):
    """1着モデル。kind＝SM（レース内ソフトマックス）／PL（1〜3着の順番の尤度）。"""
    lab = (lambda t: t["y_win"].to_numpy(float)) if kind == "SM" else (lambda t: np.nan_to_num(t["res_rank"].to_numpy(float)))
    p = dict(TM.PARAMS, seed=seed, num_threads=THREADS, metric="None", objective=stage.softmax_obj(6) if kind == "SM" else joint.pl_obj)
    ds = lgb.Dataset(tr[E.FEATS], lab(tr), categorical_feature=E.CATS)
    if va is None:
        return lgb.train(p, ds, num_boost_round=rounds)
    dv = lgb.Dataset(va[E.FEATS], lab(va), reference=ds)
    return lgb.train(p, ds, num_boost_round=rounds, valid_sets=[dv], feval=stage.softmax_eval(6) if kind == "SM" else joint.pl_eval,
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def link(b, s, A):
    """新しい1着の確率と、A の P(2着|1着)・P(3着|1・2着) から3連単を作る。"""
    pw = stage.softmax(b.predict(s[E.FEATS], num_threads=THREADS).reshape(-1, 6))
    _, p2, p3, _ = RK.decompose(A)
    t = pw[:, RK.I] * p2 * p3
    return (t / t.sum(1, keepdims=True)).astype(np.float32)


def run_M(which: str) -> None:
    kinds = ("SM", "PL") if which == "inner" else (json.loads((OUT / "m.json").read_text(encoding="utf-8"))["kind"],)
    jobs = [(k, s) for k in kinds for s in SEEDS if not (OUT / f"resM{k}_{which}_s{s}.pkl").exists()]
    if jobs:
        df = pd.read_pickle(E.FEAT_PKL)
        sp = E.split(df)
        a, b = ("inner_tr", "inner_va") if which == "inner" else ("train", "dev")
        tr, ev = (df.iloc[E.rows_of(sp[x])].reset_index(drop=True) for x in (a, b))
        del df
        gc.collect()
    for k, s in jobs:
        t0 = time.time()
        if which == "inner":
            m = fit_win(tr, k, s, va=ev)
            it = m.best_iteration
        else:
            it = load(OUT / f"resM{k}_inner_s{s}.pkl")["iters"]
            m = fit_win(tr, k, s, rounds=it)
        ra = load(E.OUT / f"resA_s{s}.pkl")
        A, ids = (ra["tri_inner"], ra["ids_inner"]) if which == "inner" else (ra["tri"], ra["ids"])
        assert (ids == ev["race_id"].to_numpy()[::6]).all()
        dump({"ids": ids, "tri": link(m, ev, A), "iters": it, "seed": s}, OUT / f"resM{k}_{which}_s{s}.pkl")
        if which == "full" and s == 42:
            (OUT / "modelM_s42.txt").write_text(m.model_to_string(num_iteration=it), encoding="utf-8")
        log(f"M {k} {which} 種{s}：本数 {it}（{time.time() - t0:.0f}秒、最大メモリ {peak_mb():.0f}MB）")
        del m
        gc.collect()
    if which == "inner":
        T = load(WORK / "table.pkl")
        out = {}
        for k in kinds:
            out[k] = {"m": [], "logloss": [], "alone": [], "D": []}
            for s in SEEDS:
                e, n = eval_data(T, "inner", s), load(OUT / f"resM{k}_inner_s{s}.pkl")["tri"]
                ll = {float(g): logloss(O.mix(n, e["D"], g), e["y"]) for g in MS_GRID}
                g = min(ll, key=ll.get)
                for q, x in (("m", g), ("logloss", ll[g]), ("alone", ll[1.0]), ("D", ll[0.0])):
                    out[k][q].append(x)
        best = min(kinds, key=lambda k: np.mean(out[k]["logloss"]))
        (OUT / "m.json").write_text(json.dumps({"kind": best, "m": dict(zip(map(str, SEEDS), out[best]["m"])), "detail": out}, indent=1), encoding="utf-8")
        log(f"M：{best}、詳細 {out}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    O.low_priority()
    WORK.mkdir(parents=True, exist_ok=True)
    for c in sys.argv[1:]:
        if c == "table":
            cmd_table()
        elif c in ("baseA", "baseB"):
            cmd_base(c[-1])
        else:
            which, tag = ("inner", c[5:]) if c.startswith("inner") else ("full", c[4:])
            if which == "full" and not (OUT / "select.json").exists():
                raise SystemExit("先に experiment_rank_eval.py select で主な案を決める")
            run_M(which) if tag == "M" else run_rank(tag, which)
        gc.collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
