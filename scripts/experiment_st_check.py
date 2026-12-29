"""実験（2026-12-21）本番STの分布モデル：データリークの確認と1日分の時間。
実行: .venv/Scripts/python.exe scripts/experiment_st_check.py → models/experiments/st/check.log

(0) STモデルの入力・シミュレーションの要約の列の名前に res_・y_ が無いこと
(a1) ST の過去の集計（出走数・ST の合計・コース別・直近30走・F の回数・直近の F からの日数）を、開発期間から抜き取った200艇について
     SQL で「レース日より前」の走だけから数え直して照合。使った過去走の最新日がレース日より前であること
(a2) 区切りごとの STモデルの学習に使った行の最終日と、残差の分布に使った行の最終日が、その区切りの始まりより前であること
(b) 未来を消したデータバンク（その日より後のレースを削除し、その日の res_ 列を空に）で、集計・STモデルの予測・
    シミュレーションの要約を作り直し、保存した値と一致すること（3日）。1日分の時間もここで測る
(c) 学習済みの A+ST・B+ST（種42）で、開発期間の300レースを着順・決まり手・本番ST を消した表から予測し直し、同じ確率になること
"""
import json
import pickle
import shutil
import sqlite3
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from boatrace import features, multistage as MS, st_model as S, stage  # noqa: E402
import experiment_multistage as E  # noqa: E402
import experiment_st as X  # noqa: E402
import experiment_st_train as T  # noqa: E402
from train_model import keep_full_races  # noqa: E402

STARTED = "(e.res_rank IS NOT NULL OR substr(trim(IFNULL(e.res_rank_text,'')),1,1) IN ('F','L','S'))"
ST_OK = f"({STARTED} AND e.res_st IS NOT NULL)"
CL = "MIN(MAX(e.res_st,-0.2),0.5)"


def load_models():
    md = X.OUT / "models_st"
    ms = [lgb.Booster(model_str=(md / f"q{int(a * 100):02d}.txt").read_text(encoding="utf-8")) for a in S.ALPHAS]
    vocab = json.loads((md / "vocab.json").read_text(encoding="utf-8"))
    return ms, vocab


def st_features_for(df_day, h, ms, vocab, pools, U):
    """1日分（6行ずつ）の ST の要約を作る（本番に入れる場合の手順そのもの）。"""
    cn = S.counts(df_day, h)
    sth = S.rates(cn, X.load_k())
    Xm = S.matrix(df_day, sth, vocab)
    q = np.sort(np.stack([m.predict(Xm) for m in ms], 1), 1)
    n = len(df_day) // 6
    wb = S.wind_bin(pd.to_numeric(df_day["bi_wind_speed_m"], errors="coerce").to_numpy(float)).reshape(n, 6)[:, 0]
    sim = S.simulate(q.reshape(n, 6, 3), df_day["course"].to_numpy(int).reshape(n, 6), wb, pools, *U)
    return cn, q, sim.reshape(-1, len(S.SIM_FEATURES))


def run() -> None:
    lines = []

    def p(m=""):
        lines.append(m)
        print(m, flush=True)

    p(f"# 本番STの分布モデルのリーク確認（{datetime.now():%Y-%m-%d %H:%M}）")
    names = S.ST_INPUTS + S.SIM_FEATURES
    p(f"\n## (0) 列の名前に res_・y_ が無い：{not [c for c in names if c.startswith(('res_', 'y_'))]}"
      f"（STモデルの入力 {len(S.ST_INPUTS)}列、要約 {len(S.SIM_FEATURES)}列）")
    df = X.load_feat()
    cn = pd.read_pickle(X.STC_PKL)
    con = E.connect()
    rng = np.random.default_rng(5)
    dev_rows = np.flatnonzero(df["race_date"].to_numpy() >= E.V_START.isoformat())
    bad, late, nchk = 0, 0, 0
    for i in rng.choice(dev_rows, 200, replace=False):
        d, tb, crs = df.at[i, "race_date"], int(df.at[i, "toban"]), int(df.at[i, "course"])
        lo = (date.fromisoformat(d) - timedelta(days=365)).isoformat()
        base = f"FROM entries e JOIN races r USING(race_id) WHERE r.res_status='成立' AND e.toban=? AND r.race_date < ?"
        n1, s1, mx = con.execute(f"SELECT SUM({ST_OK}), SUM(CASE WHEN {ST_OK} THEN {CL} ELSE 0 END), MAX(r.race_date) "
                                 f"{base} AND r.race_date >= ?", [tb, d, lo]).fetchone()
        n2, s2 = con.execute(f"SELECT SUM({ST_OK}), SUM(CASE WHEN {ST_OK} THEN {CL} ELSE 0 END) {base} AND r.race_date >= ? "
                             f"AND e.res_course=?", [tb, d, lo, crs]).fetchone()
        nf = con.execute(f"SELECT COUNT(*) {base} AND r.race_date >= ? AND substr(trim(IFNULL(e.res_rank_text,'')),1,1)='F'",
                         [tb, d, lo]).fetchone()[0]
        lastf = con.execute(f"SELECT MAX(r.race_date) {base} AND substr(trim(IFNULL(e.res_rank_text,'')),1,1)='F'",
                            [tb, d]).fetchone()[0]
        l30 = con.execute(f"SELECT COUNT(*), SUM(v), MAX(dt) FROM (SELECT {CL} v, r.race_date dt {base} AND {ST_OK} "
                          f"ORDER BY r.race_date DESC, r.race_no DESC LIMIT 30)", [tb, d]).fetchone()
        late += int((mx is not None and mx >= d) or (l30[2] is not None and l30[2] >= d))
        dayf = (date.fromisoformat(d) - date.fromisoformat(lastf)).days if lastf else np.nan
        exp = np.array([n1 or 0, s1 or 0, n2 or 0, s2 or 0, nf, l30[0], l30[1] or 0, dayf], float)
        got = cn.loc[i, ["n_st_ok", "n_st_sum", "c_st_ok", "c_st_sum", "n_flying", "l30_cnt", "l30_st_sum", "days_f"]].to_numpy(float)
        nchk += 1
        if not np.allclose(exp, got, atol=1e-6, equal_nan=True):
            bad += 1
            if bad <= 3:
                p(f"  不一致の例 行{i} {d}: SQL={exp.tolist()} 集計={got.tolist()}")
    p(f"\n## (a1) ST の過去の集計：抜き取り {nchk} 艇を SQL（レース日より前の走だけ）で数え直し"
      f"\n- 不一致 {bad} 件。使った過去走の最新日がレース日以降だった件数 {late}")

    fj = json.loads((X.OUT / "fitst.json").read_text(encoding="utf-8"))
    pj = json.loads((X.OUT / "pools.json").read_text(encoding="utf-8"))
    p("\n## (a2) 区切りごとの STモデルの学習の行・残差の分布の行の最終日（どちらも区切りの始まりより前であること）")
    p("| 区切り | 始まり | 学習の最終日 | 残差の分布の最終日 | 残差の作り方 | 前か |")
    p("|---|---|---|---|---|---|")
    for k, b in fj["blocks"].items():
        pl = pj[str(k)]
        okk = b["train_last_date"] < b["start"] and pl["last_date"] < b["start"]
        p(f"| {k} | {b['start']} | {b['train_last_date']} | {pl['last_date']} | {pl['source']} | {'はい' if okk else 'いいえ'} |")

    # (b) 未来を消したデータバンク
    sim_all = pd.read_pickle(X.SIM_PKL)
    qq = pickle.load(open(X.Q_PKL, "rb"))
    pools = pickle.load(open(X.POOL_PKL, "rb"))[X.DEV]
    ms, vocab = load_models()
    U = S.uniforms(X.n_draw())
    tmp = X.WORK / "truncated.db"
    E.log("写しをさらに複製中（未来を消すため）…")
    shutil.copyfile(E.DB_COPY, tmp)
    w = sqlite3.connect(tmp)
    res_e = [r[1] for r in w.execute("PRAGMA table_info(entries)") if r[1].startswith("res_")]
    res_r = [r[1] for r in w.execute("PRAGMA table_info(races)") if r[1].startswith("res_")]
    p("\n## (b) 未来を消したデータバンクで作り直し（その日より後のレースを削除し、その日の res_ 列を空にする）")
    timing = {}
    for d in ["2026-11-20", "2026-06-10", "2026-01-15"]:
        w.execute("DELETE FROM payouts WHERE race_id IN (SELECT race_id FROM races WHERE race_date >= ?)", (d,))
        w.execute("DELETE FROM entries WHERE race_id IN (SELECT race_id FROM races WHERE race_date > ?)", (d,))
        w.execute("DELETE FROM races WHERE race_date > ?", (d,))
        w.execute(f"UPDATE entries SET {', '.join(c + '=NULL' for c in res_e)} "
                  "WHERE race_id IN (SELECT race_id FROM races WHERE race_date = ?)", (d,))
        w.execute(f"UPDATE races SET {', '.join(c + '=NULL' for c in res_r)} WHERE race_date = ?", (d,))
        w.execute("DELETE FROM racer_periods WHERE available_from > ?", (d,))
        w.commit()
        t0 = time.time()
        after = keep_full_races(features.build(w, d, d, require_result=False, technique=True))
        t_feat = time.time() - t0
        t1 = time.time()
        h = S.load_history(w, d)
        t_hist = time.time() - t1
        t2 = time.time()
        cn_t, q_t, sim_t = st_features_for(after, h, ms, vocab, pools, U)
        t_st = time.time() - t2
        # 履歴を直近400日に絞った場合（本番に入れる場合の読み込みを軽くする案）と一致するか
        lo = (date.fromisoformat(d) - timedelta(days=400)).isoformat()
        t3 = time.time()
        h400 = S.load_history(w, d, start=lo)
        t_h400 = time.time() - t3
        _, _, sim_400 = st_features_for(after, h400, ms, vocab, pools, U)
        b = df.reset_index().rename(columns={"index": "_i"})
        b = b[b["race_date"] == d]
        a = after.reset_index(drop=True).assign(_j=np.arange(len(after)))
        mg = b[["race_id", "boat_no", "_i"]].merge(a[["race_id", "boat_no", "_j"]], on=["race_id", "boat_no"]).sort_values("_i")
        cols = [c for c in cn.columns if c != "race_id"]
        cdiff = int((~np.isclose(cn.loc[mg["_i"], cols].to_numpy(float), cn_t.loc[mg["_j"], cols].to_numpy(float), equal_nan=True)).sum())
        qdiff = float(np.nanmax(np.abs(qq["q"][mg["_i"]] - q_t[mg["_j"]])))
        s0, s1 = sim_all.loc[mg["_i"]].to_numpy(float), sim_t[mg["_j"]].astype(float)
        sdiff = float(np.nanmax(np.abs(s0 - s1)))
        nan_mis = int((np.isnan(s0) != np.isnan(s1)).sum())
        d400 = float(np.nanmax(np.abs(sim_400[mg["_j"]].astype(float) - s1)))
        nr = len(mg) // 6
        timing[d] = {"races": nr, "features_build": t_feat, "history_full": t_hist, "history_400": t_h400, "st_part": t_st}
        p(f"- {d}：{nr} レース。不一致 集計 {cdiff} 件、STモデルの予測の差の最大 {qdiff:.2e}、要約の差の最大 {sdiff:.2e}（空の位置の違い {nan_mis}）。"
          f"履歴を直近400日に絞った場合の要約の差の最大 {d400:.2e}")
        p(f"  - 時間：features.build {t_feat:.1f}秒、履歴の読み込み（全期間）{t_hist:.1f}秒（直近400日 {t_h400:.1f}秒）、"
          f"集計＋STモデル＋シミュレーション {t_st:.1f}秒")
    w.close()
    tmp.unlink()

    # (c)
    p("")
    full = T.load_df()
    sp = E.split(full)
    pick = np.sort(rng.choice(sp["dev"], 300, replace=False))
    sub = full.iloc[E.rows_of(pick)].reset_index(drop=True)
    del full
    sub2 = sub.copy()
    sub2["res_rank"] = np.nan
    sub2["res_technique"] = None
    sub2["y_win"] = 0
    sub2["y_top2"] = 0
    md = X.OUT / "models_AST_s42"
    if md.exists():
        mw = lgb.Booster(model_str=(md / "win.txt").read_text(encoding="utf-8"))
        s2 = {k: lgb.Booster(model_str=(md / f"S_{k}.txt").read_text(encoding="utf-8")) for k in ("stage2", "stage3")}
        tri = [stage.race_trifecta(s2, x, x[T.FE], mw.predict(x[T.FE]).reshape(-1, 6)) for x in (sub, sub2)]
        p(f"## (c) A+ST（種42、a 版）：300レースを着順を消した表から予測し直し → 3連単の確率の差の最大 {np.abs(tri[0] - tri[1]).max():.2e}")
    mdb = X.OUT / "models_BST_s42"
    if mdb.exists():
        k = E.load_k()
        _, cn_m, pos = E.load_all()
        cs = cn_m.iloc[E.rows_of(pick)].reset_index(drop=True)
        del cn_m
        models = {n: lgb.Booster(model_str=(mdb / f"{n}.txt").read_text(encoding="utf-8")) for n in ("joint", "cond2", "cond3")}
        out = []
        for x in (sub, sub2):
            rates = MS.player_rates(cs, k)
            out.append(T.predict_BST(models, MS.Races(x, T.FE, E.CATS, rates, pos), MS.Races(x, E.FEATS, E.CATS, rates, pos), k)[2])
        p(f"## (c) B+ST（種42）：同じ300レースを着順・決まり手を消した表から予測し直し → 3連単の確率の差の最大 {np.abs(out[0] - out[1]).max():.2e}")
    p("- 本番ST（res_st）は下流の表にそもそも無い（STの要約は前日までの履歴とレース前の値だけから作る。(b) で確認）")
    (X.OUT / "check.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (X.OUT / "timing_day.json").write_text(json.dumps(timing, ensure_ascii=False, indent=1), encoding="utf-8")
    E.log(f"保存 {X.OUT / 'check.log'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run()
