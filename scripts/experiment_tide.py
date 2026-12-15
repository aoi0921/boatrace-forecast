"""実験（2026-12-15）：大村の潮位と、選手のコース別の着順の回数。その2：特徴量・リーク確認・学習。

期間は前回の大村の実験（experiment_omura.py）と同じ：学習 2023-12-09〜2025-12-07／検証 2025-12-08〜2026-12-07。
今回は本番と同じ win 方式（各艇の1着確率から2連複を作る）を基準にする。木の本数・γ・補正 C1b の b・推奨しきい値は
学習期間の最後の182日で決める（retrain.py と同じ）。win 方式では2着以内モデルを使わないので、1着モデルだけ学習する。
潮の lag は experiment_tide_analyze.py が学習期間の大村だけで選んだ値（lag.json）を使う。

案
  base  今の作り方（features.FEATURES）。前回の base の1着モデルをそのまま使う（同じ特徴量・同じ期間・同じ設定）
  T1    ＋潮の特徴量（tide_form.TIDE_FEATURES。大村だけ、他の場は空）
  T2    ＋潮の状態×コースの過去の成績（tide_form.TIDE_COURSE_FEATURES。大村だけ）
  T12   ＋T1＋T2
  R     ＋選手のコース別の着順の回数（course_ranks.COURSE_RANK_FEATURES。全場）
  ALL   ＋T1＋T2＋R
  base_s1/base_s2  base と同じ特徴量で、乱数の種だけ変えて学習し直したもの（学び直しの偶然のぶれの目安）
  R_s1/R_s2        R を同じ種 1・2 で学習したもの（base と R を種3つずつの平均で比べる）

実行（.venv/Scripts/python.exe）:
  scripts/experiment_tide.py feat   … 新しい特徴量を作って保存（前回の features.pkl と同じ行の順）
  scripts/experiment_tide.py check  … リーク確認
  scripts/experiment_tide.py train  … 案ごとに学習（済んだ案は飛ばす＝続きから）
出力: models/experiments/omura_tide/
"""
import json
import pickle
import sqlite3
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from boatrace import adjust, combos, config, features, form, tide, tide_form  # noqa: E402
from boatrace.course_ranks import COURSE_RANK_FEATURES, add_course_ranks  # noqa: E402
import experiment_omura as EO  # noqa: E402
from retrain import LABELS, RECOMMEND_SHARE  # noqa: E402
from train_model import GAMMA_GRID, PARAMS, all_probs, evaluate, payouts, pick_threshold_by_share, to_matrix  # noqa: E402

OUT = config.MODEL_DIR / "experiments" / "omura_tide"
EXTRA_PKL = OUT / "features_extra.pkl"
THREADS = 6  # PCを占有しすぎないよう、12コア中6つ
BASE = list(features.FEATURES)
TF, TCF, RCF = tide_form.TIDE_FEATURES, tide_form.TIDE_COURSE_FEATURES, COURSE_RANK_FEATURES
NEW = TF + TCF + RCF
VARIANTS = {"base": BASE, "T1": BASE + TF, "T2": BASE + TCF, "T12": BASE + TF + TCF, "R": BASE + RCF,
            "ALL": BASE + TF + TCF + RCF,
            # 学び直しの偶然のぶれを測る対照：特徴量は base と同じで、乱数の種（bagging・列の抜き取り）だけ変える
            "base_s1": BASE, "base_s2": BASE, "R_s1": BASE + RCF, "R_s2": BASE + RCF}
SEEDS = {"base_s1": 1, "base_s2": 2, "R_s1": 1, "R_s2": 2}
CATS = features.CATEGORICAL + ["tide_state"]


def log(m):
    print(m, flush=True)


def lag_h() -> float:
    return float(json.loads((OUT / "lag.json").read_text(encoding="utf-8"))["lag_h"])


def make_extra(con, df: pd.DataFrame, h: pd.DataFrame, hs, ev, lag: float) -> pd.DataFrame:
    """df（features.pkl の行）に新しい特徴量を足して返す（行の順序は保つ）。"""
    dl = tide_form.deadlines(con, h["race_date"].min(), df["race_date"].max())
    x = tide_form.add_tide(df, dl, hs, ev, lag)
    x = tide_form.add_tide_course(x, h, dl, hs, ev, lag)
    return add_course_ranks(x, h)


def load_all() -> pd.DataFrame:
    df = pd.read_pickle(EO.FEAT_PKL)
    ex = pd.read_pickle(EXTRA_PKL)
    assert (ex["race_id"].to_numpy() == df["race_id"].to_numpy()).all()
    assert (ex["boat_no"].to_numpy() == df["boat_no"].to_numpy()).all()
    for c in NEW:
        df[c] = ex[c].to_numpy()
    return df


# ---------------------------------------------------------------- 特徴量
def feat():
    con = EO.connect()
    df = pd.read_pickle(EO.FEAT_PKL)
    log(f"前回の特徴量 {len(df):,} 行。履歴を読み込み…")
    h = form.load_history(con, EO.T.isoformat())
    hs, ev = tide.load()
    lag = lag_h()
    log(f"新しい特徴量を作成（lag={lag} 時間）…")
    x = make_extra(con, df[["race_id", "race_date", "venue_code", "toban", "course", "boat_no"]], h, hs, ev, lag)
    x = x[["race_id", "boat_no"] + NEW]
    for c in NEW:
        x[c] = x[c].astype("float32")
    x.to_pickle(EXTRA_PKL)
    om = df["venue_code"].astype(int) == 24
    va = df["race_date"] >= EO.V_START.isoformat()
    log("欠損の割合（検証・大村）: " + ", ".join(f"{c}={x.loc[om & va, c].isna().mean():.1%}" for c in TF + TCF))
    log("欠損の割合（検証・全場）: " + ", ".join(f"{c}={x.loc[va, c].isna().mean():.1%}" for c in ("rc_n", "rc_p1")))
    log(f"保存 {EXTRA_PKL}")


# ---------------------------------------------------------------- リーク確認
def _brute(h, dl_om, hs, ev, lag, row):
    """1艇について素直な計算（過去走をしぼり込んで数える）。使った過去走の最新日も返す。"""
    d = pd.Timestamp(row.race_date)
    past = h[(h["date"] < d) & (h["date"] >= d - pd.Timedelta(days=365))]
    res, used = {}, []
    rc = past[(past["toban"] == row.toban) & (past["res_course"] == row.course)]
    used.append(rc)
    st = rc[rc["started"] == 1]
    res["rc_n"] = len(st)
    for k in range(1, 7):
        res[f"rc_c{k}"] = int((st["res_rank"] == k).sum())
        res[f"rc_p{k}"] = res[f"rc_c{k}"] / len(st) if len(st) else np.nan
    if int(row.venue_code) == 24:
        po = past[past["venue_code"] == 24].merge(dl_om, on=["race_date", "race_no"], how="left")
        po = po.assign(ts=tide_form.tide_for(po, hs, ev, lag)["tide_state"].to_numpy())
        c = po[(po["res_course"] == row.course) & (po["started"] == 1)]
        s = c[c["ts"] == row.tide_state]
        used.append(c)
        res["tc_starts"] = len(s)
        res["tc_win_rate"] = s["win"].mean() if len(s) else np.nan
        res["tc_top2_diff"] = (s["top2"].mean() if len(s) else np.nan) - (c["top2"].mean() if len(c) else np.nan)
    mx = max((u["date"].max() for u in used if len(u)), default=pd.NaT)
    return res, mx


def check() -> int:
    con = EO.connect()
    df = load_all()
    h = form.load_history(con, EO.T.isoformat())
    hs, ev = tide.load()
    lag = lag_h()
    dl = tide_form.deadlines(con, h["race_date"].min(), EO.T.isoformat())
    dl_om = dl[dl["venue_code"] == 24][["race_date", "race_no", "deadline_time"]]
    rng = np.random.default_rng(1)
    ok = True
    va = df[df["race_date"] >= EO.V_START.isoformat()].reset_index(drop=True)
    # (0) 潮の特徴量は日時だけで決まる：締切予定時刻から直接計算し直して一致するか（大村の検証期間 全行）
    om = va[va["venue_code"].astype(int) == 24]
    r = om[["race_id"]].merge(dl[["race_id", "race_date", "deadline_time"]], on="race_id", how="left")
    again = tide_form.tide_for(r, hs, ev, lag)
    same = np.allclose(np.nan_to_num(om[TF].to_numpy(float), nan=-999), np.nan_to_num(again.to_numpy(float), nan=-999),
                       atol=1e-3)
    log(f"(0) 潮の特徴量＝締切予定時刻と潮位ファイルだけから計算し直した値と一致: {same}（{len(om):,} 艇）。"
        f"大村以外で値が入っている行: {int(va.loc[va['venue_code'].astype(int) != 24, TF + TCF].notna().any(axis=1).sum())}")
    ok &= same
    # (a) 抜き取り：大村200艇＋全場100艇。素直な計算と一致し、使った過去走の日付がすべてレース日より前か
    idx = np.concatenate([rng.choice(np.flatnonzero(va["venue_code"].astype(int) == 24), 200, replace=False),
                          rng.choice(len(va), 100, replace=False)])
    bad = mis = 0
    for row in va.iloc[idx].itertuples():
        ref, mx = _brute(h, dl_om, hs, ev, lag, row)
        if pd.notna(mx) and mx >= pd.Timestamp(row.race_date):
            bad += 1
        for k, v in ref.items():
            got = getattr(row, k)
            if not ((pd.isna(v) and pd.isna(got)) or (pd.notna(v) and pd.notna(got) and abs(float(v) - float(got)) < 1e-4)):
                mis += 1
                if mis <= 5:
                    log(f"  不一致 {row.race_id} 艇{row.boat_no} {k}: 素直={v} 本体={got}")
    log(f"(a) 抜き取り300艇: 使った過去走の日付がレース日以降={bad} / 素直な計算との不一致={mis}")
    ok &= bad == 0 and mis == 0
    # (b) 未来（当日以降／翌日以降）の結果を消した履歴で作り直しても同じ値か（大村の開催日5日＋他場の日2日）
    days = list(rng.choice(sorted(om["race_date"].unique()), 5, replace=False)) + \
        list(rng.choice(sorted(va["race_date"].unique()), 2, replace=False))
    for cut in days:
        day = df[df["race_date"] == cut][["race_id", "race_date", "venue_code", "toban", "course", "boat_no"] + NEW]
        cutt = pd.Timestamp(cut)
        for name, hh in (("当日以降を削除", h[h["date"] < cutt]), ("翌日以降を削除", h[h["date"] <= cutt])):
            again = make_extra(con, day.drop(columns=NEW), hh, hs, ev, lag)
            a, b = day[NEW].to_numpy(float), again[NEW].to_numpy(float)
            same = np.allclose(np.nan_to_num(a, nan=-999), np.nan_to_num(b, nan=-999), atol=1e-4)
            log(f"(b) {cut} {name}: 値が同じ={same}（{len(day)} 艇）")
            ok &= same
    log("リーク確認: " + ("合格" if ok else "不合格"))
    return 0 if ok else 1


# ---------------------------------------------------------------- 学習（win 方式）
def _fit(tr, feats, va=None, rounds=3000, seed=None):
    p = dict(PARAMS, num_threads=THREADS) if seed is None else dict(PARAMS, num_threads=THREADS, seed=seed)
    cats = [c for c in CATS if c in feats]
    dtr = lgb.Dataset(tr[feats], tr["y_win"], categorical_feature=cats, free_raw_data=False)
    if va is None:
        return lgb.train(p, dtr, num_boost_round=rounds)
    dva = lgb.Dataset(va[feats], va["y_win"], categorical_feature=cats, reference=dtr)
    return lgb.train(p, dtr, num_boost_round=rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])


def _settings(con, inner_va, mw, feats):
    """γ・補正 C1b（win 方式の2連複に掛ける b）・しきい値を学習期間の最後の半年で決める（retrain.py と同じ）。"""
    ids = to_matrix(inner_va, "race_id")[:, 0]
    pays = {bt: payouts(con, EO.INNER_START.isoformat(), EO.A_END.isoformat(), n) for bt, (n, _) in combos.BET_TYPES.items()}
    pw = mw.predict(inner_va[feats]).reshape(-1, 6)
    gl = {(a, b): evaluate(ids, combos.trifecta_from_win(pw, a, b), pays["sanrentan"], LABELS["sanrentan"])["logloss"]
          for a in GAMMA_GRID for b in GAMMA_GRID}
    gamma = list(min(gl, key=gl.get))
    pair = all_probs(inner_va, mw, mw, "win", *gamma, feats=feats)["nirenpuku"]
    adj = adjust.fit(inner_va, pw, pair, tuple(gamma), parts=("c1b",))
    probs = all_probs(inner_va, mw, mw, "win", *gamma, feats=feats, adjust_params=adj)
    th = {bt: pick_threshold_by_share(evaluate(ids, probs[bt], pays[bt], LABELS[bt])["_maxp"], RECOMMEND_SHARE)
          for bt in LABELS}
    return gamma, adj, th


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    con = EO.connect()
    df = load_all()
    d = df["race_date"]
    train_ = df[(d >= EO.A_START.isoformat()) & (d <= EO.A_END.isoformat())]
    inner_tr = train_[train_["race_date"] < EO.INNER_START.isoformat()]
    inner_va = train_[train_["race_date"] >= EO.INNER_START.isoformat()]
    test = df[d >= EO.V_START.isoformat()]
    log(f"学習 {len(train_) // 6:,} / 内側検証の開始 {EO.INNER_START} / 検証 {len(test) // 6:,} レース")
    for name, feats in VARIANTS.items():
        path = OUT / f"res_{name}.pkl"
        if path.exists():
            log(f"{name}: 保存済み（飛ばす）")
            continue
        log(f"{name}: 学習中…（特徴量 {len(feats)} 個）")
        if name == "base":  # 前回の base の1着モデル（同じ特徴量・期間・設定）をそのまま使う
            with open(EO.OUT / "res_base.pkl", "rb") as f:
                b = pickle.load(f)
            mwi = lgb.Booster(model_str=b["base_models"]["win_i"])
            mw = lgb.Booster(model_str=b["win_model"])
            it = b["iterations"]["win"]
        else:
            seed = SEEDS.get(name)
            mwi = _fit(inner_tr, feats, inner_va, seed=seed)
            it = mwi.best_iteration
            mw = _fit(train_, feats, rounds=it, seed=seed)
        gamma, adj, th = _settings(con, inner_va, mwi, feats)
        pw = mw.predict(test[feats], num_threads=THREADS).reshape(-1, 6)
        res = {"name": name, "feats": feats, "method": "win", "gamma": gamma, "adjust": adj, "threshold": th,
               "race_id": to_matrix(test, "race_id")[:, 0], "pw": pw, "q": np.zeros_like(pw),
               "iterations": {"win": it}, "win_model": mw.model_to_string()}
        with open(path, "wb") as f:
            pickle.dump(res, f)
        log(f"  {name}: 本数={it} γ={gamma} 補正={adj} しきい値={th}")
    log("学習おわり")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.exit({"feat": feat, "check": check, "train": train}[cmd]() or 0)
