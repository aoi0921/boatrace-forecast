"""実験（2026-12-21）本番STの分布モデル：予測ST差の要約（st_model.SIM_FEATURES 13列）を足した下流のモデル。

A+ST：今の本番の作り方（A）の1着モデル win に13列を足す。2着・3着（stage2・stage3）にも足す版を並べて作り、
      どちらを A+ST とするかは学習期間の最後の182日の3連単の対数損失で決める（開発期間は見ない）。
B+ST：案B の③（1着艇×決まり手）だけに13列を足す。④⑤（2着・3着）は B と同じ（85列＋B の追加列）。
期間・本数の決め方・種は前段階（scripts/experiment_multistage.py）と同じ。特徴量は前段階の features.pkl に
scripts/experiment_st.py sim の結果を横に足したもの（行の並びは同じ）。
実行：.venv/Scripts/python.exe scripts/experiment_st_train.py trainA 42 1 2 / trainB 42 1 2
出力：models/experiments/st/resAST_s{種}.pkl・resBST_s{種}.pkl（種42はモデルも）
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
from boatrace import features, multistage as MS, st_model as S, stage  # noqa: E402
import experiment_multistage as E  # noqa: E402
import experiment_st as X  # noqa: E402
import train_model as TM  # noqa: E402

FEATS, CATS, THREADS = E.FEATS, E.CATS, E.THREADS
FE = FEATS + S.SIM_FEATURES
log = E.log


def load_df() -> pd.DataFrame:
    df = pd.read_pickle(E.FEAT_PKL)
    sim = pd.read_pickle(X.SIM_PKL)
    assert len(sim) == len(df)
    for c in S.SIM_FEATURES:
        df[c] = sim[c].to_numpy(np.float32)
    return df


def save_models(name: str, models: dict) -> None:
    md = X.OUT / f"models_{name}_s42"
    md.mkdir(parents=True, exist_ok=True)
    for k, m in models.items():
        (md / f"{k}.txt").write_text(m.model_to_string(), encoding="utf-8")


# ---------------------------------------------------------------- A+ST
def cmd_trainA(seed: int) -> None:
    path = X.OUT / f"resAST_s{seed}.pkl"
    if path.exists():
        log(f"A+ST 種{seed}：済み")
        return
    df = load_df()
    sp = E.split(df)
    features.FEATURES = FE                        # 実行中だけ差し替え（ファイルは変えない）
    TM.PARAMS.update(seed=seed, num_threads=THREADS)
    sub = {k: df.iloc[E.rows_of(v)].reset_index(drop=True) for k, v in sp.items()}
    del df
    t0 = time.time()
    va, dv = sub["inner_va"], sub["dev"]
    log(f"A+ST 種{seed}：内側（win に13列、stage は 85列版と98列版）")
    mw_i = TM.fit(sub["inner_tr"], "y_win", va)
    st_i = {f: {f"stage{k}": stage.fit(sub["inner_tr"], cols, CATS, TM.PARAMS, k, valid=va) for k in stage.STAGES}
            for f, cols in (("F", FEATS), ("S", FE))}
    iters = {"win": mw_i.best_iteration, **{f"{f}{k}": m.best_iteration for f, d in st_i.items() for k, m in d.items()}}
    log(f"A+ST 種{seed}：本数 {iters}")
    pw_i = mw_i.predict(va[FE], num_threads=THREADS).reshape(-1, 6)
    tri_inner = {"w": stage.race_trifecta(st_i["F"], va, va[FEATS], pw_i),
                 "a": stage.race_trifecta(st_i["S"], va, va[FE], pw_i)}
    del st_i
    log(f"A+ST 種{seed}：全期間で学習し直し")
    mw = TM.fit(sub["train"], "y_win", rounds=iters["win"])
    st_f = {f: {k: stage.fit(sub["train"], cols, CATS, TM.PARAMS, int(k[-1]), rounds=iters[f"{f}{k}"]) for k in ("stage2", "stage3")}
            for f, cols in (("F", FEATS), ("S", FE))}
    t1 = time.time()
    pw = mw.predict(dv[FE], num_threads=THREADS).reshape(-1, 6)
    tri = {}
    for f, cols, tag in (("F", FEATS, "w"), ("S", FE, "a")):
        p2 = stage.predict_cond(st_f[f]["stage2"], dv, dv[cols], 2, threads=THREADS)
        p3 = stage.predict_cond(st_f[f]["stage3"], dv, dv[cols], 3, threads=THREADS)
        tri[tag] = stage.trifecta(pw, p2, p3).astype(np.float32)
        if tag == "w":
            t_pred = time.time() - t1
    imp = {"win": pd.Series(mw.feature_importance("gain"), index=mw.feature_name())}
    for f in st_f:
        for k, m in st_f[f].items():
            imp[f"{f}{k}"] = pd.Series(m.feature_importance("gain"), index=m.feature_name())
    res = {"ids": dv["race_id"].to_numpy()[::6], "ids_inner": va["race_id"].to_numpy()[::6],
           "tri": tri, "tri_inner": {k: v.astype(np.float32) for k, v in tri_inner.items()}, "pw": pw.astype(np.float32),
           "iterations": iters, "importance": imp, "seed": seed, "pred_seconds_dev": t_pred,
           "train_seconds": time.time() - t0}
    if seed == 42:
        save_models("AST", {"win": mw, **{f"{f}_{k}": m for f in st_f for k, m in st_f[f].items()}})
    with open(path, "wb") as fh:
        pickle.dump(res, fh, protocol=4)
    log(f"A+ST 種{seed}：保存 {path.name}（全体 {time.time() - t0:.0f}秒）")


# ---------------------------------------------------------------- B+ST
def fit_joint(R, win, tech, idx, params, valid=None, rounds=3000):
    def mat(ix):
        ix = ix[(win[ix] >= 0) & (tech[ix] >= 0)]
        M, r, b, t, sizes = MS.joint_matrix(R.subset(ix))
        return M, MS.joint_label(r, b, t, win[ix], tech[ix]), sizes
    names, cats = MS.joint_names(R.feats), CATS + ["ms_tech"]
    M, y, sz = mat(idx)
    if valid is None:
        return MS.fit_np(M, y, names, cats, params, MS.seg_obj(sz), rounds=rounds)
    Mv, yv, szv = mat(valid)
    return MS.fit_np(M, y, names, cats, params, MS.seg_obj(sz), MS.seg_eval(szv), Mv, yv)


def predict_BST(models, Rj, Rc, k):
    pj = MS.predict_joint(models["joint"], Rj, threads=THREADS)
    p2 = MS.predict_cond(models["cond2"], Rc, 2, k["pos2"], threads=THREADS)
    p3 = MS.predict_cond(models["cond3"], Rc, 3, k["pos3"], threads=THREADS)
    return pj, p2, MS.trifecta(pj, p2, p3)


def cmd_trainB(seed: int) -> None:
    path = X.OUT / f"resBST_s{seed}.pkl"
    if path.exists():
        log(f"B+ST 種{seed}：済み")
        return
    k = E.load_k()
    df = load_df()
    _, cn, pos = E.load_all()
    sp = E.split(df)
    win, tech, order, _ = MS.labels(df, df["res_technique"])
    ids = df["race_id"].to_numpy()[::6]
    rates = MS.player_rates(cn, k)
    del cn
    Rj = MS.Races(df, FE, CATS, rates, pos)       # ③ 用（13列あり）
    Rc = MS.Races(df, FEATS, CATS, rates, pos)    # ④⑤ 用（B と同じ）
    del df, rates
    params = dict(TM.PARAMS, seed=seed, num_threads=THREADS)
    t0 = time.time()
    log(f"B+ST 種{seed}：③ 1着×決まり手（13列あり、内側）")
    inner = {"joint": fit_joint(Rj, win, tech, sp["inner_tr"], params, valid=sp["inner_va"])}
    for st in (2, 3):
        log(f"B+ST 種{seed}：{st}着（B と同じ、内側）")
        inner[f"cond{st}"] = E.fit_cond(Rc, win, tech, order, sp["inner_tr"], st, k[f"pos{st}"], params, valid=sp["inner_va"])
    iters = {n: m.best_iteration for n, m in inner.items()}
    log(f"B+ST 種{seed}：本数 {iters}")
    _, _, tri_inner = predict_BST(inner, Rj.subset(sp["inner_va"]), Rc.subset(sp["inner_va"]), k)
    del inner
    log(f"B+ST 種{seed}：全期間で学習し直し")
    full = {"joint": fit_joint(Rj, win, tech, sp["train"], params, rounds=iters["joint"])}
    for st in (2, 3):
        full[f"cond{st}"] = E.fit_cond(Rc, win, tech, order, sp["train"], st, k[f"pos{st}"], params, rounds=iters[f"cond{st}"])
    t1 = time.time()
    pj, p2, tri = predict_BST(full, Rj.subset(sp["dev"]), Rc.subset(sp["dev"]), k)
    t_pred = time.time() - t1
    rb = E.OUT / f"resB_s{seed}.pkl"           # ④ が B と同じに作れたか（同じ種・同じデータなら一致するはず）
    same_p2 = float(np.abs(pickle.load(open(rb, "rb"))["p2"] - p2).max()) if rb.exists() else None
    log(f"B+ST 種{seed}：④ の開発期間の確率と B の保存値の差の最大 {same_p2}")
    imp = {n: pd.Series(m.feature_importance("gain"), index=m.feature_name()) for n, m in full.items()}
    res = {"ids": ids[sp["dev"]], "tri": tri.astype(np.float32), "tri_inner": tri_inner.astype(np.float32),
           "ids_inner": ids[sp["inner_va"]], "pj": pj, "same_p2_as_B": same_p2, "iterations": iters,
           "importance": imp, "seed": seed, "pred_seconds_dev": t_pred, "train_seconds": time.time() - t0}
    if seed == 42:
        save_models("BST", full)
    with open(path, "wb") as fh:
        pickle.dump(res, fh, protocol=4)
    log(f"B+ST 種{seed}：保存 {path.name}（開発期間の予測 {t_pred:.0f}秒、全体 {time.time() - t0:.0f}秒）")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd in ("trainA", "trainB"):
        for s in (sys.argv[2:] or ["42", "1", "2"]):
            (cmd_trainA if cmd == "trainA" else cmd_trainB)(int(s))
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
