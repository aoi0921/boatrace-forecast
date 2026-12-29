"""実験（2026-12-21）：決まり手を中間の目標にした多段モデル（案B）と、今の本番の作り方（案A）を同じ条件で作る。

設計：docs/design_multistage_simulation.md（3章③④⑤、6章、8章、9章）。共通部分：src/boatrace/multistage.py。
A：今の本番の作り方（1着モデル＋段階型 stage2・stage3、特徴量は FEATURES＋決まり手の傾向18列＝retrain.py --technique）。
   3連単は 1着モデル×stage2×stage3 で作る（γ・2連複の補正は3連単に掛からない。2連複・3連複も3連単から足す）。
B：③1着×決まり手の同時モデル → ④決まり手を条件にした2着 → ⑤決まり手を条件にした3着。
期間：学習 2023-12-16〜2025-12-14（retrain.py の TRAIN_DAYS=730 と同じ数え方。設定は最後の182日 2025-06-16〜で決める）
      開発 2025-12-15〜2026-12-14。最終テスト（2026-12-18〜）は読まない（特徴量も 2026-12-14 までしか作らない）。
データは写しのデータバンク（読み取り専用）。本番の data/boatrace.db・models/ 直下・candidate・site・state は触らない。

実行（.venv/Scripts/python.exe）：
  scripts/experiment_multistage.py feat         … 特徴量・過去の回数・決まり手×位置の表を作って保存
  scripts/experiment_multistage.py kfit         … 平滑化の強さ k を学習期間の最後の182日で決める（k.json）
  scripts/experiment_multistage.py check        … データリークの確認（check.log）
  scripts/experiment_multistage.py trainA 42    … A を種42で学習・予測（済んでいれば飛ばす）
  scripts/experiment_multistage.py trainB 42    … B を種42で学習・予測（済んでいれば飛ばす）
評価は scripts/experiment_multistage_eval.py。出力：models/experiments/multistage/
"""
import json
import pickle
import sqlite3
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from boatrace import config, features, multistage as MS, stage  # noqa: E402
import train_model as TM  # noqa: E402
from train_model import keep_full_races  # noqa: E402

WORK = Path(r"C:\Users\USER\AppData\Local\Temp\claude\s\166112368231\scratchpad\multistage")
DB_COPY = WORK / "boatrace_copy.db"
OUT = config.MODEL_DIR / "experiments" / "multistage"
FEAT_PKL, COUNT_PKL, POS_PKL = WORK / "features.pkl", WORK / "counts.pkl", WORK / "pos.pkl"
A_START, A_END = date(2023, 12, 16), date(2025, 12, 14)
INNER_START = A_END - timedelta(days=181)            # 2025-06-16（学習期間の最後の182日）
V_START, T_END = date(2025, 12, 15), date(2026, 12, 14)
THREADS = 10
FEATS = list(features.FEATURES) + list(features.TECH_FEATURES)
CATS = list(features.CATEGORICAL)
KEEP = ["race_id", "race_date", "boat_no", "toban", "res_rank", "y_win", "y_top2", "res_technique"]


def log(m: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)


def connect(path: Path = DB_COPY):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


# ---------------------------------------------------------------- 特徴量
def attach_technique(con, df: pd.DataFrame) -> pd.DataFrame:
    """ラベル用にそのレースの決まり手（res_technique）を付ける。特徴量には入れない（FEATS に無い）。"""
    t = pd.read_sql_query("SELECT race_id, res_technique FROM races WHERE race_date BETWEEN ? AND ?", con,
                          params=(df["race_date"].min(), df["race_date"].max())).set_index("race_id")["res_technique"]
    return df.assign(res_technique=df["race_id"].map(t))


def downcast(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)
    return df


def cmd_feat() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    con = connect()
    log(f"特徴量を作成中（{A_START}〜{T_END}、決まり手の傾向入り）…")
    df = keep_full_races(features.build(con, A_START.isoformat(), T_END.isoformat(), technique=True))
    df = attach_technique(con, df)
    df = downcast(df[list(dict.fromkeys(KEEP + FEATS))].copy())
    log(f"{len(df) // 6:,} レース。保存 {FEAT_PKL}")
    df.to_pickle(FEAT_PKL)
    log("過去の結果を読み込み中（データの最初〜2026-12-14）…")
    h = MS.load_history(con, "0000-00-00", T_END.isoformat())
    log(f"履歴 {len(h):,} 走。選手×コース×決まり手の回数…")
    cn = MS.player_counts(df[["race_date", "venue_code", "toban", "course"]], h)
    cn.to_pickle(COUNT_PKL)
    log("決まり手×位置の表…")
    pos = MS.PosTable(h)
    with open(POS_PKL, "wb") as f:
        pickle.dump(pos, f, protocol=4)
    log(f"保存 {COUNT_PKL} / {POS_PKL}")


def load_all():
    df = pd.read_pickle(FEAT_PKL)
    cn = pd.read_pickle(COUNT_PKL)
    with open(POS_PKL, "rb") as f:
        pos = pickle.load(f)
    return df, cn, pos


# ---------------------------------------------------------------- k（平滑化の強さ）を学習期間の最後の182日で決める
def _nll(p, y):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def cmd_kfit() -> None:
    df, cn, pos = load_all()
    n = len(df) // 6
    dates = df["race_date"].to_numpy().reshape(n, 6)[:, 0]
    inner = (dates >= INNER_START.isoformat()) & (dates <= A_END.isoformat())
    rows = np.repeat(inner, 6)
    win, tech, order, info = MS.labels(df, df["res_technique"])
    log(f"ラベルの内訳（全期間）: {info}")
    course = df["course"].to_numpy(int)
    raw_t = df["res_technique"].map(MS.TECH_CODE).to_numpy(float)
    is_win = df["res_rank"].to_numpy(float) == 1
    out, table = {"own": [], "ven": [], "lost": []}, {}
    for kind in ("own", "ven", "lost"):
        for t in range(MS.NT):
            ll = {}
            for k in MS.K_GRID:
                kk = {x: [k] * MS.NT for x in ("own", "ven", "lost")}
                v = MS.player_rates(cn, kk)[kind][:, t]
                if kind == "lost":
                    y = (~is_win) & (raw_t == t)
                    ok = rows & ~np.isnan(v)
                else:
                    y = is_win & (raw_t == t)
                    ok = rows & ~np.isnan(v) & MS.ALLOWED[np.clip(course, 0, 7), t]
                ll[k] = _nll(v[ok], y[ok].astype(float))
            best = min(ll, key=ll.get)
            out[kind].append(best)
            table[f"{kind}_{MS.TECHS[t]}"] = ll
    # 決まり手×位置（場の率を全国へ寄せる k）
    R = MS.Races(df, ["course"], [], MS.player_rates(cn, {x: [10] * MS.NT for x in ("own", "ven", "lost")}), pos)
    ri = np.flatnonzero(inner & (win >= 0) & (tech >= 0))
    for st in (2, 3):
        rr_l, cand_l = [], []
        for r_ in ri:
            if st == 3 and order[r_, 1] == 0:
                continue
            taken = {win[r_]} | ({order[r_, 1] - 1} if st == 3 else set())
            for b in range(6):
                if b not in taken:
                    rr_l.append(r_)
                    cand_l.append(b)
        rr, cand = np.array(rr_l), np.array(cand_l)
        y = ((order[rr, st - 1] - 1) == cand).astype(float)
        ll = {}
        for k in MS.K_GRID:
            if st == 2:
                nat, ven = pos.pos2(R.di[rr], R.venue[rr], R.course[rr, win[rr]], tech[rr], R.course[rr, cand], k)
            else:
                nat, ven = pos.pos3(R.di[rr], R.venue[rr], R.course[rr, win[rr]], tech[rr],
                                    R.course[rr, order[rr, 1] - 1], R.course[rr, cand], k)
            ok = ~np.isnan(ven)
            ll[k] = _nll(ven[ok], y[ok])
        out[f"pos{st}"] = min(ll, key=ll.get)
        table[f"pos{st}"] = ll
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "k.json").write_text(json.dumps({"k": out, "label_info": info, "nll": table,
                                            "chosen_on": [INNER_START.isoformat(), A_END.isoformat()]},
                                           ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"k = {out}")


def load_k() -> dict:
    return json.loads((OUT / "k.json").read_text(encoding="utf-8"))["k"]


# ---------------------------------------------------------------- 分割
def split(df: pd.DataFrame):
    n = len(df) // 6
    d = df["race_date"].to_numpy().reshape(n, 6)[:, 0]
    tr = d <= A_END.isoformat()
    return {"inner_tr": np.flatnonzero(tr & (d < INNER_START.isoformat())),
            "inner_va": np.flatnonzero(tr & (d >= INNER_START.isoformat())),
            "train": np.flatnonzero(tr), "dev": np.flatnonzero(d >= V_START.isoformat())}


def rows_of(races: np.ndarray) -> np.ndarray:
    return (races[:, None] * 6 + np.arange(6)).ravel()


# ---------------------------------------------------------------- A（今の本番の作り方）
def cmd_trainA(seed: int) -> None:
    path = OUT / f"resA_s{seed}.pkl"
    if path.exists():
        log(f"A 種{seed}：済み")
        return
    df, _, _ = load_all()
    sp = split(df)
    features.FEATURES = FEATS                    # 実行中だけ差し替え（ファイルは変えない）
    TM.PARAMS.update(seed=seed, num_threads=THREADS)
    sub = {k: df.iloc[rows_of(v)].reset_index(drop=True) for k, v in sp.items()}
    del df
    t0 = time.time()
    log(f"A 種{seed}：1着モデル（内側）")
    mw_i = TM.fit(sub["inner_tr"], "y_win", sub["inner_va"])
    st_i = {f"stage{k}": stage.fit(sub["inner_tr"], FEATS, CATS, TM.PARAMS, k, valid=sub["inner_va"]) for k in stage.STAGES}
    iters = {"win": mw_i.best_iteration, **{k: m.best_iteration for k, m in st_i.items()}}
    log(f"A 種{seed}：本数 {iters}")
    va = sub["inner_va"]
    pw_i = mw_i.predict(va[FEATS], num_threads=THREADS).reshape(-1, 6)
    tri_inner = stage.race_trifecta(st_i, va, va[FEATS], pw_i)
    log(f"A 種{seed}：全期間で学習し直し")
    mw = TM.fit(sub["train"], "y_win", rounds=iters["win"])
    st_f = {k: stage.fit(sub["train"], FEATS, CATS, TM.PARAMS, int(k[-1]), rounds=iters[k]) for k in st_i}
    dv = sub["dev"]
    t1 = time.time()
    pw = mw.predict(dv[FEATS], num_threads=THREADS).reshape(-1, 6)
    p2 = stage.predict_cond(st_f["stage2"], dv, dv[FEATS], 2, threads=THREADS)
    p3 = stage.predict_cond(st_f["stage3"], dv, dv[FEATS], 3, threads=THREADS)
    tri = stage.trifecta(pw, p2, p3)
    t_pred = time.time() - t1
    imp = {"win": pd.Series(mw.feature_importance("gain"), index=mw.feature_name())}
    for k, m in st_f.items():
        imp[k] = pd.Series(m.feature_importance("gain"), index=m.feature_name())
    res = {"ids": dv["race_id"].to_numpy()[::6], "tri": tri.astype(np.float32), "tri_inner": tri_inner.astype(np.float32),
           "ids_inner": va["race_id"].to_numpy()[::6], "pw": pw.astype(np.float32), "p2": p2.astype(np.float32),
           "iterations": iters, "importance": imp, "seed": seed, "pred_seconds_dev": t_pred,
           "train_seconds": time.time() - t0}
    if seed == 42:
        md = OUT / "models_A_s42"
        md.mkdir(parents=True, exist_ok=True)
        (md / "win.txt").write_text(mw.model_to_string(), encoding="utf-8")
        for k, m in st_f.items():
            (md / f"{k}.txt").write_text(m.model_to_string(), encoding="utf-8")
    with open(path, "wb") as f:
        pickle.dump(res, f, protocol=4)
    log(f"A 種{seed}：保存 {path.name}（開発期間の予測 {t_pred:.0f}秒、全体 {time.time() - t0:.0f}秒）")


# ---------------------------------------------------------------- B（多段モデル）
def build_races(df, cn, pos, k):
    rates = MS.player_rates(cn, k)
    return MS.Races(df, FEATS, CATS, rates, pos)


def fit_joint(R, win, tech, idx, params, valid=None, rounds=3000):
    def mat(ix):
        ix = ix[(win[ix] >= 0) & (tech[ix] >= 0)]
        sub = R.subset(ix)
        M, r, b, t, sizes = MS.joint_matrix(sub)
        y = MS.joint_label(r, b, t, win[ix], tech[ix])
        assert np.all(np.add.reduceat(y, np.concatenate([[0], np.cumsum(sizes)[:-1]])) == 1), "正解が1行に決まらない"
        return M, y, sizes
    names = MS.joint_names(FEATS)
    cats = CATS + ["ms_tech"]
    M, y, sz = mat(idx)
    if valid is None:
        return MS.fit_np(M, y, names, cats, params, MS.seg_obj(sz), rounds=rounds)
    Mv, yv, szv = mat(valid)
    return MS.fit_np(M, y, names, cats, params, MS.seg_obj(sz), MS.seg_eval(szv), Mv, yv)


def fit_cond(R, win, tech, order, idx, st, k, params, valid=None, rounds=3000):
    names = MS.cond_names(FEATS, st)
    cats = CATS + ["w_tech"]
    M, y = MS.cond_train(R.subset(idx), win[idx], tech[idx], order[idx], st, k)
    g = 7 - st
    if valid is None:
        return MS.fit_np(M, y, names, cats, params, stage.softmax_obj(g), rounds=rounds)
    Mv, yv = MS.cond_train(R.subset(valid), win[valid], tech[valid], order[valid], st, k)
    return MS.fit_np(M, y, names, cats, params, stage.softmax_obj(g), stage.softmax_eval(g), Mv, yv)


def predict_B(models, R, k, threads=THREADS):
    pj = MS.predict_joint(models["joint"], R, threads=threads)
    p2 = MS.predict_cond(models["cond2"], R, 2, k["pos2"], threads=threads)
    p3 = MS.predict_cond(models["cond3"], R, 3, k["pos3"], threads=threads)
    return pj, p2, MS.trifecta(pj, p2, p3)


def cmd_trainB(seed: int) -> None:
    path = OUT / f"resB_s{seed}.pkl"
    if path.exists():
        log(f"B 種{seed}：済み")
        return
    k = load_k()
    df, cn, pos = load_all()
    sp = split(df)
    win, tech, order, _ = MS.labels(df, df["res_technique"])
    ids = df["race_id"].to_numpy()[::6]
    R = build_races(df, cn, pos, k)
    del df, cn
    params = dict(TM.PARAMS, seed=seed, num_threads=THREADS)
    t0 = time.time()
    inner, iters = {}, {}
    log(f"B 種{seed}：③ 1着×決まり手（内側、早めの打ち切り）")
    inner["joint"] = fit_joint(R, win, tech, sp["inner_tr"], params, valid=sp["inner_va"])
    for st in (2, 3):
        log(f"B 種{seed}：{'④' if st == 2 else '⑤'} {st}着（内側）")
        inner[f"cond{st}"] = fit_cond(R, win, tech, order, sp["inner_tr"], st, k[f"pos{st}"], params, valid=sp["inner_va"])
    iters = {n: m.best_iteration for n, m in inner.items()}
    log(f"B 種{seed}：本数 {iters}。内側の予測")
    Ri = R.subset(sp["inner_va"])
    _, _, tri_inner = predict_B(inner, Ri, k)
    del inner, Ri
    log(f"B 種{seed}：全期間で学習し直し")
    full = {"joint": fit_joint(R, win, tech, sp["train"], params, rounds=iters["joint"])}
    for st in (2, 3):
        full[f"cond{st}"] = fit_cond(R, win, tech, order, sp["train"], st, k[f"pos{st}"], params, rounds=iters[f"cond{st}"])
    log(f"B 種{seed}：開発期間の予測")
    Rd = R.subset(sp["dev"])
    t1 = time.time()
    pj, p2, tri = predict_B(full, Rd, k)
    t_pred = time.time() - t1
    imp = {n: pd.Series(m.feature_importance("gain"), index=m.feature_name()) for n, m in full.items()}
    res = {"ids": ids[sp["dev"]], "tri": tri.astype(np.float32), "tri_inner": tri_inner.astype(np.float32),
           "ids_inner": ids[sp["inner_va"]], "pj": pj, "p2": p2, "iterations": iters, "importance": imp,
           "seed": seed, "k": k, "pred_seconds_dev": t_pred, "train_seconds": time.time() - t0}
    if seed == 42:
        md = OUT / "models_B_s42"
        md.mkdir(parents=True, exist_ok=True)
        for n, m in full.items():
            (md / f"{n}.txt").write_text(m.model_to_string(), encoding="utf-8")
    with open(path, "wb") as f:
        pickle.dump(res, f, protocol=4)
    log(f"B 種{seed}：保存 {path.name}（開発期間の予測 {t_pred:.0f}秒、全体 {time.time() - t0:.0f}秒）")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    OUT.mkdir(parents=True, exist_ok=True)
    if cmd == "feat":
        cmd_feat()
    elif cmd == "kfit":
        cmd_kfit()
    elif cmd == "check":
        import experiment_multistage_check as C
        C.run()
    elif cmd in ("trainA", "trainB"):
        for s in (sys.argv[2:] or ["42", "1", "2"]):
            (cmd_trainA if cmd == "trainA" else cmd_trainB)(int(s))
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
