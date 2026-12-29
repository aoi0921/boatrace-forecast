"""実験（2026-12-26）：オリジナル展示データ（一周・まわり足・直線）を足すと予測が良くなるか。4場だけで比べる。

A・B の作り方、期間、種、評価は scripts/experiment_multistage.py に合わせる（関数もそこから使う）。
比べ方は学習の前に models/experiments/oriten/plan.md に書いた。本番のデータバンク・モデル・サイトは触らない。

実行（.venv/Scripts/python.exe）：
  scripts/experiment_oriten.py feat             … 展示データの8列と、でたらめ版（同じ場・同じ期間区分の別レース）を作る
  scripts/experiment_oriten.py base             … 案2の土台（3か月ごと、その前だけで学習した A 種42 の4場の予測）
  scripts/experiment_oriten.py inner1 42 1 2    … 案1の設定期間の予測（本数もここで決める）
  scripts/experiment_oriten.py inner2 42 1 2    … 案2の設定期間の予測
  scripts/experiment_oriten.py full1 42 1 2     … 案1の開発期間の予測（全学習期間で学び直し）
  scripts/experiment_oriten.py full2 42 1 2     … 案2の開発期間の予測
  scripts/experiment_oriten.py baseB ／ inner2B・inner2D・full2B・full2D … 案2を B・D（A と B の混合）に広げる
  後ろに _x を付けると（inner1_x など）でたらめ版、_0 を付けると8列なし（作り直しの確認）。
評価は experiment_oriten_eval.py、リーク確認は experiment_oriten_check.py。
"""
import ctypes
import gc
import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from boatrace import combos, features, multistage as MS, oriten, stage  # noqa: E402
import experiment_multistage as E  # noqa: E402
import train_model as TM  # noqa: E402

WORK = Path(r"C:\Users\USER\AppData\Local\Temp\claude\s\166112368231\scratchpad\oriten")
ORI_DB = ROOT / "data" / "oriten_trial.db"
OUT = ROOT / "models" / "experiments" / "oriten"
SEEDS = (42, 1, 2)
THREADS = 8
OT = oriten.OT_FEATURES
FEATS0 = list(E.FEATS)
CATS = list(E.CATS)
BLOCKS = [("2024-06-16", "2024-09-15"), ("2024-09-16", "2024-12-15"), ("2024-12-16", "2025-03-15"),
          ("2025-03-16", "2025-06-15"), ("2025-06-16", "2025-09-15"), ("2025-09-16", "2025-12-14")]
P2 = dict(learning_rate=0.02, num_leaves=7, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
          bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=THREADS)
PERMS = np.array(combos.PERMS)
log = E.log


def low_priority() -> None:
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x00004000)   # BELOW_NORMAL


def dump(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    tmp.replace(path)


def load(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------- 特徴量
def cmd_feat() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    df = pd.read_pickle(E.FEAT_PKL)[["race_id", "race_date", "venue_code", "race_no"]].iloc[::6].reset_index(drop=True)
    meta = pd.DataFrame({"race_id": df["race_id"], "race_date": df["race_date"],
                         "venue": pd.to_numeric(df["venue_code"].astype(str)).astype(int),
                         "race_no": df["race_no"].astype(int)})
    keys, vals = oriten.load_raw(ORI_DB, E.T_END.isoformat())
    F = oriten.features_of(keys, vals)
    pos = {k: n for n, k in enumerate(zip(keys["venue"], keys["race_date"], keys["race_no"]))}
    src = np.array([pos.get(k, -1) for k in zip(meta["venue"], meta["race_date"], meta["race_no"])])
    X = np.full((len(meta), 6, len(OT)), np.nan, np.float32)
    X[src >= 0] = F[src[src >= 0]]
    # でたらめ版：同じ場・同じ期間区分の中で、レースごと入れ替える
    d = meta["race_date"].to_numpy()
    part = np.where(d < E.INNER_START.isoformat(), 0, np.where(d <= E.A_END.isoformat(), 1, 2))
    rng = np.random.default_rng(20261226)
    Xs = X.copy()
    has = ~np.isnan(X[:, :, OT.index("ot_mean_z")]).all(1)
    for v in oriten.VENUES:
        for q in range(3):
            ix = np.flatnonzero(has & (meta["venue"].to_numpy() == v) & (part == q))
            sh = rng.permutation(ix)
            same = sh == ix
            sh[same] = np.roll(sh, 1)[same]
            Xs[ix] = X[sh]
    dump({"meta": meta, "X": X, "X_shuf": Xs, "has": has, "vals": vals, "keys": keys, "src": src}, WORK / "ot.pkl")
    for v in oriten.VENUES:
        m = meta["venue"].to_numpy() == v
        log(f"場{v}: レース {m.sum():,}、展示データあり {(m & has).sum():,}（開発期間 {(m & (part == 2)).sum():,}／{(m & has & (part == 2)).sum():,}）")


def load_df(variant: str) -> pd.DataFrame:
    """variant: ot（8列あり）／x（でたらめ版）／0（8列なし）"""
    df = pd.read_pickle(E.FEAT_PKL)
    if variant != "0":
        o = load(WORK / "ot.pkl")
        assert (o["meta"]["race_id"].to_numpy() == df["race_id"].to_numpy()[::6]).all()
        X = (o["X"] if variant == "ot" else o["X_shuf"]).reshape(-1, len(OT))
        df = pd.concat([df, pd.DataFrame(X, columns=OT, index=df.index)], axis=1)
    return df


def venue4(df) -> np.ndarray:
    return np.isin(pd.to_numeric(df["venue_code"].astype(str)).to_numpy(int)[::6], oriten.VENUES)


def tri_A(mw, m2, m3, s, feats) -> np.ndarray:
    pw = mw.predict(s[feats], num_threads=THREADS).reshape(-1, 6)
    p2 = stage.predict_cond(m2, s, s[feats], 2, threads=THREADS)
    p3 = stage.predict_cond(m3, s, s[feats], 3, threads=THREADS)
    return stage.trifecta(pw, p2, p3).astype(np.float32)


# ---------------------------------------------------------------- 案1（全24場で学習し、8列を足す）
def run1(seed: int, variant: str, which: str) -> None:
    path = OUT / f"res1_{variant}_{which}_s{seed}.pkl"
    if path.exists():
        return log(f"済み {path.name}")
    feats = FEATS0 + ([] if variant == "0" else OT)
    features.FEATURES = feats                       # 実行中だけ差し替え（ファイルは変えない）
    TM.PARAMS.update(seed=seed, num_threads=THREADS)
    t0 = time.time()
    df = load_df(variant)
    sp, v4 = E.split(df), venue4(df)
    pick = lambda r: df.iloc[E.rows_of(r)].reset_index(drop=True)  # noqa: E731
    if which == "inner":
        tr, va = pick(sp["inner_tr"]), pick(sp["inner_va"])
        ev = pick(sp["inner_va"][v4[sp["inner_va"]]])
        del df
        gc.collect()
        mw = TM.fit(tr, "y_win", va)
        m = {k: stage.fit(tr, feats, CATS, TM.PARAMS, k, valid=va) for k in stage.STAGES}
        iters = {"win": mw.best_iteration, 2: m[2].best_iteration, 3: m[3].best_iteration}
    else:
        iters = load(OUT / f"res1_{variant}_inner_s{seed}.pkl")["iters"]
        tr, ev = pick(sp["train"]), pick(sp["dev"][v4[sp["dev"]]])
        del df
        gc.collect()
        mw = TM.fit(tr, "y_win", rounds=iters["win"])
        m = {k: stage.fit(tr, feats, CATS, TM.PARAMS, k, rounds=iters[k]) for k in stage.STAGES}
    tri = tri_A(mw, m[2], m[3], ev, feats)
    imp = {n: pd.Series(b.feature_importance("gain"), index=b.feature_name()) for n, b in (("win", mw), ("st2", m[2]), ("st3", m[3]))}
    dump({"ids": ev["race_id"].to_numpy()[::6], "tri": tri, "iters": iters, "importance": imp, "seed": seed}, path)
    if which == "full" and seed == 42 and variant == "ot":
        for n, b in (("win", mw), ("st2", m[2]), ("st3", m[3])):
            (OUT / f"model1_{n}_s42.txt").write_text(b.model_to_string(), encoding="utf-8")
    log(f"保存 {path.name} 本数 {iters}（{time.time() - t0:.0f}秒）")


# ---------------------------------------------------------------- 案2（土台の予測に、4場だけで上乗せを学習）
def cmd_base() -> None:
    it = load(E.OUT / "resA_s42.pkl")["iterations"]
    TM.PARAMS.update(seed=42, num_threads=THREADS)
    features.FEATURES = FEATS0
    for a, b in BLOCKS:
        path = WORK / f"base_{a}.pkl"
        if path.exists():
            continue
        df = load_df("0")
        d, v4 = df["race_date"].to_numpy()[::6], venue4(df)
        tr = df.iloc[E.rows_of(np.flatnonzero(d < a))].reset_index(drop=True)
        ev = df.iloc[E.rows_of(np.flatnonzero((d >= a) & (d <= b) & v4))].reset_index(drop=True)
        del df
        gc.collect()
        mw = TM.fit(tr, "y_win", rounds=it["win"])
        m2, m3 = (stage.fit(tr, FEATS0, CATS, TM.PARAMS, k, rounds=it[f"stage{k}"]) for k in (2, 3))
        dump({"ids": ev["race_id"].to_numpy()[::6], "tri": tri_A(mw, m2, m3, ev, FEATS0),
              "train_last": tr["race_date"].max(), "block": (a, b)}, path)
        log(f"土台 {a}〜{b}：学習の最終日 {tr['race_date'].max()}、{len(ev) // 6:,}レース")
        del tr, ev
        gc.collect()


def decompose(tri):
    """3連単 (n,120) → P(i)、P(j|i)、P(k|i,j)。"""
    t = np.asarray(tri, float)
    n = len(t)
    cube = np.zeros((n, 6, 6, 6))
    cube[:, PERMS[:, 0], PERMS[:, 1], PERMS[:, 2]] = t
    pij = cube.sum(3)
    pi = pij.sum(2)
    return pi, pij / np.clip(pi[:, :, None], 1e-300, None), cube / np.clip(pij[:, :, :, None], 1e-300, None)


CTX = ["course", "venue_code", "ex_time_diff", "ex_time_rank", "class_rank"]


def small_table(variant: str) -> dict:
    """案2の材料：4場のレースだけの、8列＋文脈5列（レース×艇×列）と着順。"""
    df = load_df(variant)
    v4 = venue4(df)
    rows = E.rows_of(np.flatnonzero(v4))
    s = df.iloc[rows]
    C = np.stack([pd.to_numeric(s[c].astype(str)).to_numpy(np.float32) for c in CTX], 1)
    C = np.concatenate([s[OT].to_numpy(np.float32), C], 1).reshape(-1, 6, len(OT) + len(CTX))
    rank = np.nan_to_num(s["res_rank"].to_numpy(float), nan=0).reshape(-1, 6)
    order = np.zeros((len(rank), 3), int)
    for k in (1, 2, 3):
        one = (rank == k).sum(1) == 1
        order[one, k - 1] = (rank[one] == k).argmax(1) + 1
    ids = s["race_id"].to_numpy()[::6]
    return {"C": C, "order": order, "row": {r: n for n, r in enumerate(ids)}}


GZ = [OT.index(f"ot_{k}_z") for k in oriten.ITEMS] + [len(OT)]      # 先に入った艇から渡す列：3つの z とコース


def rows2(C, lp, given, cand):
    """候補の艇の行：自分の列＋土台の対数確率＋先に入った艇の z とコース。C は行ごとのレース (m,6,F)。"""
    r = np.arange(len(cand))
    parts = [C[r, cand], lp[:, None]] + [C[r, g][:, GZ] for g in given]
    return np.concatenate(parts, 1).astype(np.float32)


def names2(st):
    return OT + CTX + ["base_logp"] + [f"{t}_{c}" for t in ("w", "s")[: st - 1] for c in ("lap", "turn", "str", "course")]


def make2(C, tri, order, st):
    pi, pj, pk = decompose(tri)
    ok = np.flatnonzero((order[:, :st] > 0).all(1))
    g = 7 - st
    given = [order[ok, m] - 1 for m in range(st - 1)]
    taken = np.zeros((len(ok), 6), bool)
    for gv in given:
        taken[np.arange(len(ok)), gv] = True
    cand = np.argsort(taken, 1, kind="stable")[:, :g]
    p = {1: lambda: pi[ok], 2: lambda: pj[ok, given[0]], 3: lambda: pk[ok, given[0], given[1]]}[st]()
    lp = np.log(np.clip(np.take_along_axis(p, cand, 1), 1e-9, None)).ravel()
    M = rows2(C[np.repeat(ok, g)], lp, [np.repeat(x, g) for x in given], cand.ravel())
    y = (order[np.repeat(ok, g), st - 1] - 1 == cand.ravel()).astype(np.float32)
    return M, y, lp


def fit2(C, tri, order, st, seed, valid=None, rounds=2000):
    g, nm = 7 - st, names2(st)
    M, y, lp = make2(C, tri, order, st)
    p = dict(P2, seed=seed, objective=stage.softmax_obj(g), metric="None")
    ds = lgb.Dataset(M, y, init_score=lp, feature_name=nm, categorical_feature=["venue_code"])
    if valid is None:
        return lgb.train(p, ds, num_boost_round=rounds) if rounds > 0 else None
    Mv, yv, lv = make2(*valid, st)
    dv = lgb.Dataset(Mv, yv, init_score=lv, reference=ds)
    return lgb.train(p, ds, num_boost_round=rounds, valid_sets=[dv], feval=stage.softmax_eval(g),
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def apply2(models, C, tri):
    """土台の3連単に上乗せを掛けた3連単。モデルが無い段は土台のまま。"""
    n = len(C)
    pi, pj, pk = decompose(tri)
    lg = lambda p: np.log(np.clip(p, 1e-9, None))  # noqa: E731
    w = pi.copy()
    if models[1] is not None:
        r, b = np.repeat(np.arange(n), 6), np.tile(np.arange(6), n)
        lp = lg(pi).ravel()
        w = stage.softmax((models[1].predict(rows2(C[r], lp, [], b), num_threads=THREADS) + lp).reshape(n, 6))
    q2, q3 = pj.copy(), pk.copy()
    for i in range(6):
        c5 = np.array([b for b in range(6) if b != i])
        r, b = np.repeat(np.arange(n), 5), np.tile(c5, n)
        if models[2] is not None:
            lp = lg(pj[:, i][:, c5]).ravel()
            v = models[2].predict(rows2(C[r], lp, [np.full(len(r), i)], b), num_threads=THREADS)
            q2[np.arange(n)[:, None], i, c5[None, :]] = stage.softmax((v + lp).reshape(n, 5))
        if models[3] is None:
            continue
        for j in c5:
            c4 = np.array([b for b in range(6) if b not in (i, j)])
            r, b = np.repeat(np.arange(n), 4), np.tile(c4, n)
            lp = lg(pk[:, i, j][:, c4]).ravel()
            v = models[3].predict(rows2(C[r], lp, [np.full(len(r), i), np.full(len(r), j)], b), num_threads=THREADS)
            q3[np.arange(n)[:, None], i, j, c4[None, :]] = stage.softmax((v + lp).reshape(n, 4))
    return stage.trifecta(w, q2, q3).astype(np.float32)


def mix(ta, tb, w=0.45):
    """対数で重み付けして混ぜる（experiment_multistage_eval.mix と同じ式）。"""
    from experiment_multistage_eval import mix as f
    return f(ta, tb, w)


def base_tri(kind: str, seed: int, which: str):
    """案2の材料：(区切りごとの土台の予測、上乗せを掛ける相手＝前段階の「なし」の予測)。kind は A・B・D。"""
    n = 4 if which == "inner" else 6
    bl = {k: [load(WORK / f"{'base' if k == 'A' else 'baseB'}_{a}.pkl") for a, _ in BLOCKS[:n]] for k in ("A", "B") if kind in (k, "D")}
    rs = {k: load(E.OUT / f"res{k}_s{seed}.pkl") for k in bl}
    ik, tk = ("ids_inner", "tri_inner") if which == "inner" else ("ids", "tri")
    if kind != "D":
        return bl[kind], rs[kind][ik], rs[kind][tk]
    assert all((x["ids"] == y["ids"]).all() for x, y in zip(bl["A"], bl["B"])) and (rs["A"][ik] == rs["B"][ik]).all()
    return ([{"ids": x["ids"], "tri": mix(x["tri"], y["tri"])} for x, y in zip(bl["A"], bl["B"])],
            rs["A"][ik], mix(rs["A"][tk], rs["B"][tk]).astype(np.float32))


def run2(seed: int, variant: str, which: str, kind: str = "A") -> None:
    tag = "2" if kind == "A" else "2" + kind
    path = OUT / f"res{tag}_{variant}_{which}_s{seed}.pkl"
    if path.exists():
        return log(f"済み {path.name}")
    T = small_table(variant)
    base, ids, tri0 = base_tri(kind, seed, which)
    has = ~np.isnan(T["C"][:, :, OT.index("ot_mean_z")]).all(1)

    def pack(ids, tri):
        ix = np.array([T["row"].get(r, -1) for r in ids])
        k = ix >= 0
        k[k] = has[ix[k]]
        return T["C"][ix[k]], tri[k], T["order"][ix[k]], k
    tr = [np.concatenate(x) for x in zip(*[pack(b["ids"], b["tri"])[:3] for b in base])]
    in4 = np.array([r in T["row"] for r in ids])
    ids, tri0 = ids[in4], np.asarray(tri0[in4])
    Cv, tv, ov, k = pack(ids, tri0)
    if which == "inner":
        m = {st: fit2(*tr, st, seed, valid=(Cv, tv, ov)) for st in (1, 2, 3)}
        iters = {st: b.best_iteration for st, b in m.items()}
    else:
        iters = load(OUT / f"res{tag}_{variant}_inner_s{seed}.pkl")["iters"]
        m = {st: fit2(*tr, st, seed, rounds=iters[st]) for st in (1, 2, 3)}
    tri = tri0.copy()
    tri[k] = apply2(m, Cv, tv)
    imp = {st: pd.Series(b.feature_importance("gain"), index=b.feature_name()) for st, b in m.items()}
    dump({"ids": ids, "tri": tri, "iters": iters, "importance": imp, "seed": seed, "n_train": len(tr[0])}, path)
    if which == "full" and seed == 42 and variant == "ot":
        for st, b in m.items():
            (OUT / f"model{tag}_st{st}_s42.txt").write_text(b.model_to_string(), encoding="utf-8")
    log(f"保存 {path.name} 本数 {iters}、学習 {len(tr[0]):,}レース")


# ---------------------------------------------------------------- 案2を B・D に広げるための B の土台
def cmd_baseB() -> None:
    """B（多段モデル、8列なし）を区切りごとに「その前だけ」で学習し、4場の予測を保存する。本数は resB_s42 のもの。"""
    E.THREADS = THREADS
    k, it = E.load_k(), load(E.OUT / "resB_s42.pkl")["iterations"]
    todo = [(a, b) for a, b in BLOCKS if not (WORK / f"baseB_{a}.pkl").exists()]
    if not todo:
        return
    df = load_df("0")
    d, v4 = df["race_date"].to_numpy()[::6], venue4(df)
    win, tech, order, _ = MS.labels(df, df["res_technique"])
    ids = df["race_id"].to_numpy()[::6]
    R = E.build_races(df, pd.read_pickle(E.COUNT_PKL), load(E.POS_PKL), k)
    del df
    gc.collect()
    params = dict(TM.PARAMS, seed=42, num_threads=THREADS)
    for a, b in todo:
        tr, ev = np.flatnonzero(d < a), np.flatnonzero((d >= a) & (d <= b) & v4)
        m = {"joint": E.fit_joint(R, win, tech, tr, params, rounds=it["joint"])}
        for st in (2, 3):
            m[f"cond{st}"] = E.fit_cond(R, win, tech, order, tr, st, k[f"pos{st}"], params, rounds=it[f"cond{st}"])
        tri = E.predict_B(m, R.subset(ev), k, threads=THREADS)[2].astype(np.float32)
        dump({"ids": ids[ev], "tri": tri, "train_last": d[tr].max(), "block": (a, b)}, WORK / f"baseB_{a}.pkl")
        log(f"B の土台 {a}〜{b}：学習の最終日 {d[tr].max()}、{len(ev):,}レース")
        del m
        gc.collect()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    low_priority()
    cmd, seeds = sys.argv[1], [int(s) for s in sys.argv[2:]] or list(SEEDS)
    name, _, var = cmd.partition("_")
    variant = var or "ot"
    if name == "feat":
        cmd_feat()
    elif name == "base":
        cmd_base()
    elif name == "baseB":
        cmd_baseB()
    else:
        for s in seeds:
            if name in ("inner1", "full1"):
                run1(s, variant, name[:-1])
            elif name in ("inner2", "full2"):
                run2(s, variant, name[:-1])
            elif name in ("inner2B", "inner2D", "full2B", "full2D"):
                run2(s, variant, name[:-2], name[-1])
            gc.collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
