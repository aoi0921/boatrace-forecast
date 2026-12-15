"""実験（2026-12-15）：大村（場コード24）の予測精度を上げる方法を探す。その1：特徴量・リーク確認・学習。

期間は retrain.py の A（検証）と同じ：T=2026-12-07 / 検証 2025-12-08〜2026-12-07 / 学習 2023-12-09〜2025-12-07。
設定（木の本数・2連複の方式・γ・補正 C1b・推奨しきい値）は学習期間の最後の182日で決める（build_settings と同じ手順を
重み付きでも動くように写したもの）。ランダム分割はしない。本番のファイル・models/ 直下は変えない。

案（学習が要るもの。補正・しきい値の案 D は experiment_omura_eval.py）
  base   今の作り方（features.FEATURES）
  A      ＋場に関わる直近の成績（boatrace/venue_form.py の VENUE_FEATURES。全場に同じく足す）
  B3/B10 大村のレースの重みを3倍/10倍にして学習（重みは前半で選ぶ）
  Conly  大村のレースだけで学習したモデル
  Cft    base に大村のレースだけで追加学習（追加の本数は学習期間の最後の半年の大村で決める）

実行（.venv/Scripts/python.exe）:
  scripts/experiment_omura.py feat   … 特徴量を作って保存（1回だけ）
  scripts/experiment_omura.py check  … VENUE_FEATURES のリーク確認
  scripts/experiment_omura.py train  … 案ごとに学習し、検証1年の確率を保存（済んだ案は飛ばす＝続きから）
出力: models/experiments/omura/
"""
import pickle
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from boatrace import adjust, combos, config, features, form, venue_form  # noqa: E402
from retrain import INNER_DAYS, LABELS, RECOMMEND_SHARE  # noqa: E402
from train_model import (GAMMA_GRID, PARAMS, all_probs, evaluate, keep_full_races, payouts,  # noqa: E402
                         pick_threshold_by_share, to_matrix)

OMURA = 24
T = date(2026, 12, 7)
V_START = date(2025, 12, 8)
A_START, A_END = date(2023, 12, 9), date(2025, 12, 7)
INNER_START = A_END - timedelta(days=INNER_DAYS - 1)
OUT = config.MODEL_DIR / "experiments" / "omura"
FEAT_PKL = OUT / "features.pkl"
THREADS = 8
BASE_FEATS = list(features.FEATURES)
KEEP = sorted(set(BASE_FEATS + venue_form.VENUE_FEATURES + [
    "race_id", "race_date", "toban", "motor_no", "res_rank", "y_win", "y_top2", "racer_class", "bi_exhibit_course"]))
VARIANTS = {"base": {}, "A": {"feats": BASE_FEATS + venue_form.VENUE_FEATURES},
            "B3": {"w": 3.0}, "B10": {"w": 10.0}, "Conly": {}, "Cft": {}}
SMALL = dict(PARAMS, num_leaves=15, min_data_in_leaf=50)   # 大村だけのモデル（データが少ないため小さめの木）
FT = dict(PARAMS, learning_rate=0.02)                       # 追加学習


def log(m):
    print(m, flush=True)


def connect():
    return sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)


# ---------------------------------------------------------------- 特徴量
def feat():
    OUT.mkdir(parents=True, exist_ok=True)
    con = connect()
    log(f"特徴量を作成 {A_START}〜{T}（features.build → form → venue_form）…")
    df = keep_full_races(features.build(con, A_START.isoformat(), T.isoformat()))
    log(f"  {len(df) // 6:,} レース。場の特徴量を追加中…")
    h = form.load_history(con, T.isoformat())
    df = venue_form.add_venue_form(df, h)
    del h
    df = df[KEEP]
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
    df.to_pickle(FEAT_PKL)
    log(f"保存 {FEAT_PKL}（{len(df):,} 行）")


# ---------------------------------------------------------------- リークの確認
def _brute(h, row):
    d = pd.Timestamp(row.race_date)
    past = h[h["date"] < d]
    used, res = [], {}
    vc = past[(past["venue_code"] == int(row.venue_code)) & (past["res_course"] == row.course)]
    for n in (180, 30):
        w = vc[vc["date"] >= d - pd.Timedelta(days=n)]
        used.append(w)
        st = w[w["started"] == 1]
        res[f"vc{n}_win_rate"] = st["win"].mean() if len(st) else np.nan
    pv = past[(past["venue_code"] == int(row.venue_code)) & (past["toban"] == row.toban)]
    pv = pv[pv["date"] >= d - pd.Timedelta(days=180)]
    used.append(pv)
    st = pv[pv["started"] == 1]
    res["pv180_starts"] = len(st)
    res["pv180_top2_rate"] = st["top2"].mean() if len(st) else np.nan
    mo = past[(past["venue_code"] == int(row.venue_code)) & (past["motor_no"] == row.motor_no)]
    mo = mo[mo["date"] >= d - pd.Timedelta(days=90)]
    used.append(mo)
    st = mo[mo["started"] == 1]
    res["m90_starts"] = len(st)
    res["m90_top2_rate"] = st["top2"].mean() if len(st) else np.nan
    mx = max((u["date"].max() for u in used if len(u)), default=pd.NaT)
    return res, mx


def check() -> int:
    con = connect()
    df = pd.read_pickle(FEAT_PKL)
    h = form.load_history(con, T.isoformat())
    rng = np.random.default_rng(0)
    ok = True
    # (a) 大村の検証期間から200艇＋全場から100艇：素直な計算と一致し、使った過去走の日付がすべてレース日より前か
    va = df[df["race_date"] >= V_START.isoformat()]
    idx = np.concatenate([rng.choice(np.flatnonzero(va["venue_code"].astype(int) == OMURA), 200, replace=False),
                          rng.choice(len(va), 100, replace=False)])
    bad_date = mismatch = 0
    for row in va.iloc[idx].itertuples():
        ref, mx = _brute(h, row)
        if pd.notna(mx) and mx >= pd.Timestamp(row.race_date):
            bad_date += 1
        for k, v in ref.items():
            got = getattr(row, k)
            if not ((pd.isna(v) and pd.isna(got)) or (pd.notna(v) and pd.notna(got) and abs(float(v) - float(got)) < 1e-5)):
                mismatch += 1
                if mismatch <= 5:
                    log(f"  不一致 {row.race_id} 艇{row.boat_no} {k}: 素直={v} 本体={got}")
    log(f"(a) 抜き取り300艇: 使った過去走の日付がレース日以降={bad_date} / 素直な計算との不一致={mismatch}")
    ok &= bad_date == 0 and mismatch == 0
    # (b) 未来（当日以降／翌日以降）を消した履歴で作り直しても同じ値か（大村の開催日から5日）
    cols = venue_form.VENUE_FEATURES
    om_days = sorted(va.loc[va["venue_code"].astype(int) == OMURA, "race_date"].unique())
    for cut in rng.choice(om_days, 5, replace=False):
        day = df[df["race_date"] == cut]
        cutt = pd.Timestamp(cut)
        for name, hh in (("当日以降を削除", h[h["date"] < cutt]), ("翌日以降を削除", h[h["date"] <= cutt])):
            again = venue_form.add_venue_form(day.drop(columns=cols), hh)
            a, b = day[cols].to_numpy(float), again[cols].to_numpy(float)
            same = np.allclose(np.nan_to_num(a, nan=-999), np.nan_to_num(b, nan=-999), atol=1e-5)
            log(f"(b) {cut} {name}: 値が同じ={same}")
            ok &= same
    log("欠損の割合（検証期間・大村）: " + ", ".join(
        f"{c}={va.loc[va['venue_code'].astype(int) == OMURA, c].isna().mean():.1%}" for c in cols))
    log("リーク確認: " + ("合格" if ok else "不合格"))
    return 0 if ok else 1


# ---------------------------------------------------------------- 学習（build_settings と同じ手順＋重み）
def _ds(d, feats, target, w=None, ref=None):
    weight = None if w is None else np.where(d["venue_code"].astype(int) == OMURA, w, 1.0)
    cats = [c for c in features.CATEGORICAL if c in feats]
    return lgb.Dataset(d[feats], d[target], weight=weight, categorical_feature=cats, reference=ref,
                       free_raw_data=False)


def _fit(tr, target, feats, va=None, rounds=3000, w=None, params=PARAMS, init=None, stop=100):
    p = dict(params, num_threads=THREADS)
    dtr = _ds(tr, feats, target, w)
    if va is None:
        return lgb.train(p, dtr, num_boost_round=rounds, init_model=init)
    dva = _ds(va, feats, target, w, ref=dtr)
    return lgb.train(p, dtr, num_boost_round=rounds, valid_sets=[dva], init_model=init,
                     callbacks=[lgb.early_stopping(stop, verbose=False)])


def _settings(con, inner_va, mw, mt, feats, method=None, gamma=None):
    """方式・γ・C1b・しきい値を inner_va（学習期間の最後の半年）で決める。method/gamma を渡せばそれを使う。"""
    ids = to_matrix(inner_va, "race_id")[:, 0]
    pays = {bt: payouts(con, INNER_START.isoformat(), A_END.isoformat(), n) for bt, (n, _) in combos.BET_TYPES.items()}
    if method is None:
        ll = {m: evaluate(ids, all_probs(inner_va, mw, mt, m, 1, 1, feats=feats)["nirenpuku"], pays["nirenpuku"],
                          LABELS["nirenpuku"])["logloss"] for m in ("win", "top2")}
        method = min(ll, key=ll.get)
        pw = mw.predict(inner_va[feats]).reshape(-1, 6)
        gl = {(a, b): evaluate(ids, combos.trifecta_from_win(pw, a, b), pays["sanrentan"], LABELS["sanrentan"])["logloss"]
              for a in GAMMA_GRID for b in GAMMA_GRID}
        gamma = list(min(gl, key=gl.get))
    pw = mw.predict(inner_va[feats]).reshape(-1, 6)
    pair = all_probs(inner_va, mw, mt, method, *gamma, feats=feats)["nirenpuku"]
    adj = adjust.fit(inner_va, pw, pair, tuple(gamma), parts=("c1b",))
    probs = all_probs(inner_va, mw, mt, method, *gamma, feats=feats, adjust_params=adj)
    th = {bt: pick_threshold_by_share(evaluate(ids, probs[bt], pays[bt], LABELS[bt])["_maxp"], RECOMMEND_SHARE)
          for bt in LABELS}
    return method, gamma, adj, th


def _save(name, test, mw, mt, feats, method, gamma, adj, th, extra):
    res = {"name": name, "feats": feats, "method": method, "gamma": gamma, "adjust": adj, "threshold": th,
           "race_id": to_matrix(test, "race_id")[:, 0],
           "pw": mw.predict(test[feats], num_threads=THREADS).reshape(-1, 6),
           "q": mt.predict(test[feats], num_threads=THREADS).reshape(-1, 6),
           "win_model": mw.model_to_string(), "top2_model": mt.model_to_string(), **extra}
    with open(OUT / f"res_{name}.pkl", "wb") as f:
        pickle.dump(res, f)
    log(f"  {name}: 方式={method} γ={gamma} 補正={adj} しきい値={th} "
        f"{ {k: v for k, v in extra.items() if k != 'base_models'} }")


def train():
    con = connect()
    df = pd.read_pickle(FEAT_PKL)
    d = df["race_date"]
    train_ = df[(d >= A_START.isoformat()) & (d <= A_END.isoformat())]
    inner_tr = train_[train_["race_date"] < INNER_START.isoformat()]
    inner_va = train_[train_["race_date"] >= INNER_START.isoformat()]
    test = df[d >= V_START.isoformat()]
    om = lambda x: x[x["venue_code"].astype(int) == OMURA]  # noqa: E731
    log(f"学習 {len(train_) // 6:,}（大村 {len(om(train_)) // 6:,}）/ 内側検証の開始 {INNER_START} / 検証 {len(test) // 6:,}"
        f"（大村 {len(om(test)) // 6:,}）レース")
    base_models = None
    for name, cfg in VARIANTS.items():
        path = OUT / f"res_{name}.pkl"
        if path.exists() and name != "base":
            log(f"{name}: 保存済み（飛ばす）")
            continue
        feats = cfg.get("feats", BASE_FEATS)
        w = cfg.get("w")
        if name == "base" and path.exists():
            with open(path, "rb") as f:
                b = pickle.load(f)
            base_models = b["base_models"]
            log("base: 保存済み（内側のモデルを読み込み）")
            continue
        log(f"{name}: 学習中…")
        if name in ("base", "A", "B3", "B10"):
            mwi, mti = _fit(inner_tr, "y_win", feats, inner_va, w=w), _fit(inner_tr, "y_top2", feats, inner_va, w=w)
            method, gamma, adj, th = _settings(con, inner_va, mwi, mti, feats)
            it = {"win": mwi.best_iteration, "top2": mti.best_iteration}
            mw, mt = _fit(train_, "y_win", feats, rounds=it["win"], w=w), _fit(train_, "y_top2", feats, rounds=it["top2"], w=w)
            extra = {"iterations": it}
            if name == "base":
                base_models = {"win_i": mwi.model_to_string(), "top2_i": mti.model_to_string(),
                               "method": method, "gamma": gamma, "threshold": th}
                extra["base_models"] = base_models
        elif name == "Conly":
            mwi = _fit(om(inner_tr), "y_win", feats, om(inner_va), params=SMALL, stop=50)
            mti = _fit(om(inner_tr), "y_top2", feats, om(inner_va), params=SMALL, stop=50)
            method, gamma = base_models["method"], base_models["gamma"]
            _, _, adj, _ = _settings(con, om(inner_va), mwi, mti, feats, method, gamma)
            th = base_models["threshold"]  # しきい値は全場の基準と同じ（大村だけのしきい値は案 D で）
            it = {"win": mwi.best_iteration, "top2": mti.best_iteration}
            mw = _fit(om(train_), "y_win", feats, rounds=it["win"], params=SMALL)
            mt = _fit(om(train_), "y_top2", feats, rounds=it["top2"], params=SMALL)
            extra = {"iterations": it}
        else:  # Cft：base に大村だけで追加学習
            with open(OUT / "res_base.pkl", "rb") as f:
                b = pickle.load(f)
            bwi = lgb.Booster(model_str=base_models["win_i"])
            bti = lgb.Booster(model_str=base_models["top2_i"])
            mwi = _fit(om(inner_tr), "y_win", feats, om(inner_va), params=FT, init=bwi, rounds=1000, stop=50)
            mti = _fit(om(inner_tr), "y_top2", feats, om(inner_va), params=FT, init=bti, rounds=1000, stop=50)
            add = {"win": max(mwi.best_iteration - bwi.current_iteration(), 0),
                   "top2": max(mti.best_iteration - bti.current_iteration(), 0)}
            method, gamma = base_models["method"], base_models["gamma"]
            _, _, adj, _ = _settings(con, om(inner_va), mwi, mti, feats, method, gamma)
            th = base_models["threshold"]
            bw, bt_ = lgb.Booster(model_str=b["win_model"]), lgb.Booster(model_str=b["top2_model"])
            mw = _fit(om(train_), "y_win", feats, rounds=add["win"], params=FT, init=bw) if add["win"] else bw
            mt = _fit(om(train_), "y_top2", feats, rounds=add["top2"], params=FT, init=bt_) if add["top2"] else bt_
            extra = {"added_rounds": add}
            # Cft・Conly は大村のレースだけを評価に使う
        _save(name, test, mw, mt, feats, method, gamma, adj, th, extra)
    log("学習おわり")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.exit({"feat": feat, "check": check, "train": train}[cmd]() or 0)
