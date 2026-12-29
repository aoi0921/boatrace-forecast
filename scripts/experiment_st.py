"""実験（2026-12-21）：本番STの分布モデル（設計 docs/design_multistage_simulation.md 3章②・4章、CLAUDE.md「予測の改良の進め方」の4）。

共通部分：src/boatrace/st_model.py。下流のモデル（A+ST・B+ST）は scripts/experiment_st_train.py、比較は experiment_st_eval.py、
リーク確認は experiment_st_check.py。期間・特徴量は前段階（scripts/experiment_multistage.py）と同じ。
データは前段階の写し（scratchpad\\multistage\\boatrace_copy.db、読み取り専用）と、そこで作った features.pkl。
本番の data/boatrace.db・models/ 直下・candidate・site・state は触らない。2026-12-15 以降の結果は STモデルの学習に使わず、
2026-12-15 より後の日のデータは読まない（履歴は 2026-12-14 まで）。

STモデルの学習の分け方（学習期間の行の特徴量に、その行より後の結果を入れないため）：
  学習期間を3か月ごとの区切り（BLOCKS）に分け、区切り k の行は「区切り k の始まりより前の行だけで学習したモデル」で予測する。
  最初の区切り（2023-12-16〜2024-03-15）は前のデータが無いので空（NaN）。開発期間は学習期間すべて（〜2025-12-14）で学習した1つのモデル。
  木の本数は、区切り 2025-06-16（＝学習期間の最後の182日）のモデルの早めの打ち切りで決め、ほかの区切りにも使う。
残差の分布（レース共通 c・艇ごと z）も、その区切りより前の行の「まだ見ていない期間の残差」から作る：
  区切り k≥2 は直前の2区切り（k−2, k−1）の予測の残差、区切り1 は学習に使った行の残差、開発期間は区切り6・7（最後の182日）の残差。

実行（.venv/Scripts/python.exe）：
  scripts/experiment_st.py feat    … ST の過去の集計（前日まで）と目的変数（本番ST）を作って保存
  scripts/experiment_st.py kfit    … 寄せの強さ k を学習期間の最後の182日で決める
  scripts/experiment_st.py fitst   … 区切りごとの STモデル（分位点 0.1/0.5/0.9）と全行の予測
  scripts/experiment_st.py pools   … 区切りごとの残差の分布
  scripts/experiment_st.py mcn     … シミュレーションの回数を決める（学習期間の最後の182日で）
  scripts/experiment_st.py sim     … 全行のシミュレーションの要約（下流のモデルの特徴量）
  scripts/experiment_st.py evalst  … STモデル単体の評価（開発期間。単純な基準と比べる）
出力：models/experiments/st/
"""
import json
import pickle
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from boatrace import config, st_model as S  # noqa: E402
import experiment_multistage as E  # noqa: E402
import train_model as TM  # noqa: E402

WORK = Path(r"C:\Users\USER\AppData\Local\Temp\claude\s\166112368231\scratchpad\st")
OUT = config.MODEL_DIR / "experiments" / "st"
DB_COPY, FEAT_PKL = E.DB_COPY, E.FEAT_PKL
STC_PKL, TGT_PKL, Q_PKL, POOL_PKL, SIM_PKL = (WORK / f"{n}.pkl" for n in ("sth_counts", "target", "qpred", "pools", "sim"))
BLOCKS = ["2023-12-16", "2024-03-16", "2024-06-16", "2024-09-16", "2024-12-16", "2025-03-16", "2025-06-16", "2025-09-16"]
DEV = len(BLOCKS)                         # 区切りの番号 8 ＝ 開発期間
INNER_BLOCK = BLOCKS.index(E.INNER_START.isoformat())
THREADS = E.THREADS
N_DRAW_DEFAULT = 2000
COLS = ["race_id", "race_date", "boat_no", "toban", "course", "meet_day"] + [c for c in S.BASE_INPUTS if c not in ("course", "boat_no")]
log = E.log


def load_feat() -> pd.DataFrame:
    return pd.read_pickle(FEAT_PKL)[list(dict.fromkeys(COLS))]


def block_of(dates: np.ndarray) -> np.ndarray:
    b = np.searchsorted(np.array(BLOCKS), dates, side="right") - 1
    return np.where(dates >= E.V_START.isoformat(), DEV, b)


# ---------------------------------------------------------------- feat
def cmd_feat() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    df = load_feat()
    con = E.connect()
    log(f"履歴の読み込み（データの最初〜{E.T_END}）…")
    h = S.load_history(con, E.T_END.isoformat())
    log(f"履歴 {len(h):,} 走。ST の集計（前日まで）…")
    t0 = time.time()
    cn = S.counts(df, h)
    log(f"集計 {time.time() - t0:.0f}秒。保存 {STC_PKL}")
    cn.to_pickle(STC_PKL)
    t = pd.read_sql_query(
        "SELECT e.race_id, e.boat_no, e.res_st, e.res_rank, e.res_rank_text FROM entries e JOIN races r USING(race_id) "
        "WHERE r.race_date BETWEEN ? AND ?", con, params=(E.A_START.isoformat(), E.T_END.isoformat()))
    tg = df[["race_id", "boat_no"]].merge(t, on=["race_id", "boat_no"], how="left")
    txt = tg["res_rank_text"].fillna("").str.strip()
    started = tg["res_rank"].notna() | txt.str[0].isin(["F", "L", "S"])
    tg["y_st"] = tg["res_st"].where(started & tg["res_st"].notna())
    tg["kind"] = np.select([txt.str[0] == "F", txt.str[0] == "L", txt.str[0] == "K", txt.str[0] == "S"],
                           ["F", "L", "K", "S"], "着")
    tg[["y_st", "kind"]].to_pickle(TGT_PKL)
    d = df["race_date"].to_numpy()
    tr = d <= E.A_END.isoformat()
    vc = tg.loc[tr, "kind"].value_counts().to_dict()
    log(f"目的変数（学習期間）：ST あり {int(tg.loc[tr, 'y_st'].notna().sum()):,} 艇、区分 {vc}、"
        f"F の ST の範囲 {tg.loc[tr & (tg['kind'] == 'F'), 'y_st'].min()}〜{tg.loc[tr & (tg['kind'] == 'F'), 'y_st'].max()}")


# ---------------------------------------------------------------- kfit
def cmd_kfit() -> None:
    df = load_feat()
    cn = pd.read_pickle(STC_PKL)
    y = pd.read_pickle(TGT_PKL)["y_st"].to_numpy(float)
    d = df["race_date"].to_numpy()
    rows = (d >= E.INNER_START.isoformat()) & (d <= E.A_END.isoformat()) & ~np.isnan(y)
    best, table = {}, {}
    for name, col in (("all", "sth_mean365"), ("course", "sth_cmean365"), ("dev", "sth_dev365")):
        mse = {}
        for k in S.K_GRID:
            v = S.rates(cn, {"all": k, "course": k, "dev": k})[col].to_numpy(float)
            if name == "dev":     # レース内のずれの予測として評価（本番ST − レースの平均）
                yy = y.reshape(-1, 6)
                yy = (yy - np.nanmean(yy, 1, keepdims=True)).reshape(-1)
            else:
                yy = y
            ok = rows & ~np.isnan(v) & ~np.isnan(yy)
            mse[k] = float(np.mean((np.clip(yy[ok], *S.CLIP) - v[ok]) ** 2))
        best[name] = min(mse, key=mse.get)
        table[name] = mse
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "k.json").write_text(json.dumps({"k": best, "mse": table, "chosen_on": [E.INNER_START.isoformat(), E.A_END.isoformat()]},
                                           ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"k = {best}")


def load_k() -> dict:
    return json.loads((OUT / "k.json").read_text(encoding="utf-8"))["k"]


def vocab_and_X():
    df = load_feat()
    sth = S.rates(pd.read_pickle(STC_PKL), load_k())
    vocab = S.cat_vocab(df[df["race_date"] <= E.A_END.isoformat()])
    X = S.matrix(df, sth, vocab)
    return df, X, vocab


# ---------------------------------------------------------------- fitst
def cmd_fitst() -> None:
    df, X, vocab = vocab_and_X()
    y = pd.read_pickle(TGT_PKL)["y_st"].to_numpy(float)
    d = df["race_date"].to_numpy()
    blk = block_of(d)
    has = ~np.isnan(y)
    params = dict(TM.PARAMS, seed=42, num_threads=THREADS)
    params.pop("objective")
    q = np.full((len(df), 3), np.nan, np.float32)
    info, models_full = {"blocks": {}}, {}
    t0 = time.time()
    # 本数：学習期間の最後の182日のモデル（区切り INNER_BLOCK）で決める
    tr = has & (d < BLOCKS[INNER_BLOCK])
    va = has & (blk == INNER_BLOCK) | has & (blk == INNER_BLOCK + 1)
    iters, inner = {}, {}
    for a in S.ALPHAS:
        log(f"分位点 {a}：本数を決める（学習 〜{BLOCKS[INNER_BLOCK]} の前日 {tr.sum():,} 艇、検証 {va.sum():,} 艇）")
        m = S.fit_q(X[tr], y[tr], a, params, X[va], y[va], rounds=2000)
        iters[a] = m.best_iteration
        inner[a] = m
    info["iterations"] = {str(a): v for a, v in iters.items()}
    log(f"本数 {iters}（{time.time() - t0:.0f}秒）")
    for k in range(1, DEV + 1):
        start = BLOCKS[k] if k < DEV else E.V_START.isoformat()
        tr = has & (d < start)
        rows = np.flatnonzero(blk == k)
        if k == INNER_BLOCK:
            ms = inner
        else:
            log(f"区切り {k}（{start}〜）：学習 {tr.sum():,} 艇（最終日 {d[tr].max()}）")
            ms = {a: S.fit_q(X[tr], y[tr], a, params, rounds=iters[a]) for a in S.ALPHAS}
        p = np.stack([ms[a].predict(X[rows], num_iteration=iters[a], num_threads=THREADS) for a in S.ALPHAS], 1)
        q[rows] = np.sort(p, 1)          # 分位点の交差を直す
        info["blocks"][k] = {"start": start, "train_rows": int(tr.sum()), "train_last_date": str(d[tr].max()),
                             "pred_rows": int(len(rows))}
        if k == DEV:
            models_full = ms
            info["train_seconds_full"] = None
    info["seconds_total"] = time.time() - t0
    md = OUT / "models_st"
    md.mkdir(parents=True, exist_ok=True)
    for a, m in models_full.items():
        (md / f"q{int(a * 100):02d}.txt").write_text(m.model_to_string(num_iteration=iters[a]), encoding="utf-8")
    (md / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    # 学習1回分の時間（開発用のモデル、3つの分位点）を測り直す
    t1 = time.time()
    tr = has & (d < E.V_START.isoformat())
    for a in S.ALPHAS:
        S.fit_q(X[tr], y[tr], a, params, rounds=iters[a])
    info["train_seconds_full"] = time.time() - t1
    imp = {str(a): dict(zip(S.ST_INPUTS, models_full[a].feature_importance("gain").tolist())) for a in S.ALPHAS}
    info["importance"] = imp
    with open(Q_PKL, "wb") as f:
        pickle.dump({"q": q, "block": blk}, f, protocol=4)
    (OUT / "fitst.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log(f"保存 {Q_PKL}（全体 {time.time() - t0:.0f}秒、開発用モデルの学習 {info['train_seconds_full']:.0f}秒）")


# ---------------------------------------------------------------- pools
def race_rows(df):
    return np.repeat(np.arange(len(df) // 6), 6)


def wbin_rows(df):
    return S.wind_bin(pd.to_numeric(df["bi_wind_speed_m"], errors="coerce").to_numpy(float))


def pool_source(k: int, blk: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, str]:
    """区切り k の残差の分布に使う行（すべて区切り k の始まりより前）。"""
    if k == DEV:
        return np.isin(blk, [INNER_BLOCK, INNER_BLOCK + 1]), f"区切り{INNER_BLOCK}・{INNER_BLOCK + 1}の予測の残差"
    if k == 1:
        return blk == 0, "区切り1のモデルの学習に使った行の残差"
    return np.isin(blk, [max(1, k - 2), k - 1]), f"区切り{max(1, k - 2)}〜{k - 1}の予測の残差"


def cmd_pools() -> None:
    df = load_feat()
    y = pd.read_pickle(TGT_PKL)["y_st"].to_numpy(float)
    qq = pickle.load(open(Q_PKL, "rb"))
    q, blk = qq["q"], qq["block"]
    d = df["race_date"].to_numpy()
    ri, wb = race_rows(df), wbin_rows(df)
    pools, desc = {}, {}
    for k in range(1, DEV + 1):
        src, txt = pool_source(k, blk, d)
        if k == 1:      # 区切り1 のモデルで区切り0 の行（学習に使った行）を予測し直す
            df_, X, vocab = vocab_and_X()
            del df_
            ms = {a: None for a in S.ALPHAS}
            has = ~np.isnan(y)
            tr = has & (d < BLOCKS[1])
            params = dict(TM.PARAMS, seed=42, num_threads=THREADS)
            params.pop("objective")
            it = {float(a): v for a, v in json.loads((OUT / "fitst.json").read_text(encoding="utf-8"))["iterations"].items()}
            for a in S.ALPHAS:
                ms[a] = S.fit_q(X[tr], y[tr], a, params, rounds=it[a])
            qs = np.sort(np.stack([ms[a].predict(X[blk == 0], num_threads=THREADS) for a in S.ALPHAS], 1), 1)
            qsrc = np.full_like(q, np.nan)
            qsrc[blk == 0] = qs
            del X
        else:
            qsrc = q
        ok = src & ~np.isnan(y) & ~np.isnan(qsrc[:, 1])
        last = str(d[ok].max())
        assert k == DEV or last < BLOCKS[k], "残差の分布に区切りの始まり以後の行が入った"
        pools[k] = S.make_pools(y[ok], qsrc[ok], ri[ok], wb[ok])
        pools[(k, "indep")] = S.make_pools(y[ok], qsrc[ok], ri[ok], wb[ok], decompose=False)
        desc[k] = {"source": txt, "rows": int(ok.sum()), "last_date": last, "n": pools[k]["n"]}
        log(f"区切り {k}：{txt}（{ok.sum():,} 艇、最終日 {last}）")
    with open(POOL_PKL, "wb") as f:
        pickle.dump(pools, f, protocol=4)
    (OUT / "pools.json").write_text(json.dumps(desc, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    p = pools[DEV]
    for b in range(4):
        z, c = p[b]
        log(f"開発用 風の区分{b}：z の標準偏差 {z.std():.3f} 歪み {pd.Series(z).skew():.2f}、c の標準偏差 {c.std():.4f}")


# ---------------------------------------------------------------- mcn
def _setup_sim(df, q):
    n = len(df) // 6
    return (q.reshape(n, 6, 3), df["course"].to_numpy(int).reshape(n, 6), wbin_rows(df).reshape(n, 6)[:, 0])


def cmd_mcn() -> None:
    df = load_feat()
    qq = pickle.load(open(Q_PKL, "rb"))
    pools = pickle.load(open(POOL_PKL, "rb"))
    q3, course, wb = _setup_sim(df, qq["q"])
    blk = qq["block"][::6]
    races = np.flatnonzero(blk == INNER_BLOCK)[::5][:3000]       # 学習期間の最後の182日から3000レース
    ref_U = S.uniforms(40000, seed=7)
    ref = S.simulate(q3[races], course[races], wb[races], pools[INNER_BLOCK], *ref_U)
    probs = [S.SIM_FEATURES.index(c) for c in S.SIM_FEATURES if c.startswith(("sts_p_", "sts_race"))]
    rows, res = [], {}
    for N in (250, 500, 1000, 2000, 5000, 10000):
        t0 = time.time()
        v = S.simulate(q3[races], course[races], wb[races], pools[INNER_BLOCK], *S.uniforms(N, seed=11))
        sec = time.time() - t0
        err = np.abs(v[:, :, probs] - ref[:, :, probs])
        err = err[~np.isnan(err)]
        er = np.abs(v[:, :, S.SIM_FEATURES.index("sts_e_rank")] - ref[:, :, S.SIM_FEATURES.index("sts_e_rank")]).ravel()
        res[N] = {"mean_abs": float(err.mean()), "p99": float(np.quantile(err, 0.99)), "max": float(err.max()),
                  "rank_mean_abs": float(er.mean()), "sec_per_race": sec / len(races)}
        log(f"N={N}: 確率の誤差 平均 {err.mean():.4f}・99% {np.quantile(err, 0.99):.4f}・最大 {err.max():.4f}、"
            f"順位の期待値の誤差 {er.mean():.4f}、1レース {sec / len(races) * 1000:.2f}ミリ秒")
    ok = [N for N, r in res.items() if r["mean_abs"] <= 0.003 and r["p99"] <= 0.015]
    chosen = min(ok) if ok else 10000
    (OUT / "mcn.json").write_text(json.dumps({"results": res, "chosen": chosen, "rule": "確率の誤差の平均≤0.003 かつ 99%点≤0.015（40,000回を基準）",
                                              "races": int(len(races))}, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"回数 = {chosen}")


def n_draw() -> int:
    p = OUT / "mcn.json"
    return json.loads(p.read_text(encoding="utf-8"))["chosen"] if p.exists() else N_DRAW_DEFAULT


# ---------------------------------------------------------------- sim
def cmd_sim() -> None:
    df = load_feat()
    qq = pickle.load(open(Q_PKL, "rb"))
    pools = pickle.load(open(POOL_PKL, "rb"))
    q3, course, wb = _setup_sim(df, qq["q"])
    blk = qq["block"][::6]
    U = S.uniforms(n_draw())
    out = np.full((len(q3), 6, len(S.SIM_FEATURES)), np.nan, np.float32)
    t0 = time.time()
    for k in range(1, DEV + 1):
        r = np.flatnonzero(blk == k)
        t1 = time.time()
        for s in range(0, len(r), 5000):
            rr = r[s:s + 5000]
            out[rr] = S.simulate(q3[rr], course[rr], wb[rr], pools[k], *U)
        log(f"区切り {k}：{len(r):,} レース {time.time() - t1:.0f}秒")
    sim = pd.DataFrame(out.reshape(-1, len(S.SIM_FEATURES)), columns=S.SIM_FEATURES)
    sim.to_pickle(SIM_PKL)
    log(f"保存 {SIM_PKL}（{time.time() - t0:.0f}秒、回数 {len(U[0])}）。区切り0（最初の3か月）は空")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    fn = {"feat": cmd_feat, "kfit": cmd_kfit, "fitst": cmd_fitst, "pools": cmd_pools, "mcn": cmd_mcn, "sim": cmd_sim}
    if cmd == "evalst":
        import experiment_st_unit as U
        U.run()
    elif cmd in fn:
        fn[cmd]()
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
