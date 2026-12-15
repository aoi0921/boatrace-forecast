"""実験（2026-12-15）：勝ち方の型・隣の艇との関係（実験1）と、6艇を同時に比べるモデル（実験2）。その1：特徴量・リーク確認・学習。

期間は前回までと同じ（retrain.py の A）：学習 2023-12-09〜2025-12-07／検証 2025-12-08〜2026-12-07。
木の本数は学習期間の最後の182日で早めの打ち切りで決め、学習期間全体で学習し直す。確率の作り方の値（γ・割引・b・温度）と
推奨しきい値は experiment_joint_eval.py が検証の前半（〜2026-05-06）で決め、後半で評価する。ランダム分割はしない。
特徴量の土台は前回の大村の実験で作った models/experiments/omura/features.pkl（features.build と同じ値）。

モデル（乱数の種 42・1・2 の3つずつ。base は前回の omura_tide の res_base / res_base_s1 / res_base_s2 をそのまま使う）
  F    1着の2値モデル（本番と同じ）＋勝ち方の型・隣の艇との関係（style_form.STYLE_FEATURES）
  SM   1着をレース内のソフトマックスで学ぶ（今の特徴量）
  PL   Plackett–Luce（1〜3着の順番。今の特徴量）
  LR   LightGBM の lambdarank（1着=3・2着=2・3着=1。今の特徴量。確率は点数×温度のソフトマックス）
  ST2  段階型：1着の艇が決まったときの、残り5艇の2着の確率（今の特徴量＋1着の艇の情報）
  ST3  段階型：1・2着が決まったときの、残り4艇の3着の確率

実行（.venv/Scripts/python.exe）:
  scripts/experiment_joint.py feat          … 実験1の特徴量（k の選択を含む）
  scripts/experiment_joint.py check         … リーク確認
  scripts/experiment_joint.py train NAME..  … 学習（済んだものは飛ばす＝続きから）。NAME 省略で全部
出力: models/experiments/race_model/
"""
import gc
import json
import pickle
import sqlite3
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from boatrace import config, features, joint, style_form  # noqa: E402
import experiment_omura as EO  # noqa: E402
from train_model import PARAMS, to_matrix  # noqa: E402

OUT = config.MODEL_DIR / "experiments" / "race_model"
STYLE_PKL = OUT / "features_style.pkl"
TIDE_OUT = config.MODEL_DIR / "experiments" / "omura_tide"
THREADS = 6  # 12コア中6つ（PCを占有しすぎない）
SEEDS = [42, 1, 2]
BASE = list(features.FEATURES)
SF = style_form.STYLE_FEATURES
NEED = sorted(set(BASE + ["race_id", "race_date", "toban", "res_rank", "y_win"]))
CATS = features.CATEGORICAL


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def connect():
    return sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)


def load_base() -> pd.DataFrame:
    df = pd.read_pickle(EO.FEAT_PKL)[NEED]
    return df


def load_all() -> pd.DataFrame:
    df = load_base()
    ex = pd.read_pickle(STYLE_PKL)
    assert (ex["race_id"].to_numpy() == df["race_id"].to_numpy()).all()
    assert (ex["boat_no"].to_numpy() == df["boat_no"].to_numpy()).all()
    for c in SF:
        df[c] = ex[c].to_numpy()
    return df


def techniques(con, race_ids) -> pd.Series:
    t = pd.read_sql_query("SELECT race_id, res_technique FROM races WHERE race_date BETWEEN ? AND ?", con,
                          params=(EO.A_START.isoformat(), EO.T.isoformat()))
    return pd.Series(race_ids).map(dict(zip(t["race_id"], t["res_technique"])))


# ---------------------------------------------------------------- 実験1の特徴量
def feat():
    OUT.mkdir(parents=True, exist_ok=True)
    con = connect()
    df = load_base()
    log(f"土台の特徴量 {len(df):,} 行。履歴を読み込み…")
    h = style_form.load_history(con, EO.T.isoformat())
    log(f"履歴 {len(h):,} 走。窓の回数を作成…")
    cn = style_form.counts(df, h)
    tr = ((df["race_date"] >= EO.A_START.isoformat()) & (df["race_date"] <= EO.A_END.isoformat())).to_numpy()
    y = style_form.outcome_targets(df, techniques(con, df["race_id"].to_numpy()))
    log("k を学習期間の行だけで選択…")
    k = style_form.choose_k(cn, y, tr, df["course"].to_numpy(int))
    log(f"k = {k}")
    (OUT / "k.json").write_text(json.dumps(k, ensure_ascii=False, indent=1), encoding="utf-8")
    x = style_form.add_style(df[["race_id", "race_date", "venue_code", "toban", "course", "boat_no", "bi_wind_dir",
                                  "bi_wind_speed_m", "bi_exhibit_st", "f30_avg_st", "exhibition_time"]], h, k)
    x = x[["race_id", "boat_no"] + SF]
    for c in SF:
        x[c] = x[c].astype("float32")
    x.to_pickle(STYLE_PKL)
    va = (df["race_date"] >= EO.V_START.isoformat()).to_numpy()
    log("欠損の割合（検証）: " + ", ".join(f"{c}={x.loc[va, c].isna().mean():.1%}" for c in SF))
    log("平均（検証）: " + ", ".join(f"{c}={x.loc[va, c].mean():.3f}" for c in SF))
    log(f"保存 {STYLE_PKL}")


# ---------------------------------------------------------------- リーク確認
def _brute(h, row, k):
    """1艇について素直な計算（過去走を窓でしぼり込んで数える）。使った過去走の最新日も返す。"""
    d = pd.Timestamp(row.race_date)
    past = h[(h["date"] < d) & (h["date"] >= d - pd.Timedelta(days=365)) & h["res_course"].notna()]
    mine = past[(past["toban"] == row.toban) & (past["res_course"] == row.course)]
    allc = past[past["res_course"] == row.course]
    res = {"sf_n": mine["started"].sum()}
    for name in style_form.SF_RATES:
        col = style_form._NUM[name]
        prior = allc[col].sum() / allc["started"].sum() if allc["started"].sum() else np.nan
        res[name] = (mine[col].sum() + np.nan_to_num(prior) * k[name]) / (mine["started"].sum() + k[name])
    a = past[(past["toban"] == row.toban) & (past["res_course"] >= 2)]
    aa = past[past["res_course"] >= 2]
    res["sa_n"] = a["started"].sum()
    for name, col in (("sa_makuri", "w_att"), ("sa_sashi", "w_sashi")):
        prior = aa[col].sum() / aa["started"].sum()
        res[name] = (a[col].sum() + prior * k[name]) / (a["started"].sum() + k[name])
    st = past[past["started"] == 1]
    vc = st[(st["venue_code"] == int(row.venue_code)) & (st["res_course"] == row.course)]
    d8 = style_form.wind_dir8([row.bi_wind_dir]).iloc[0]
    s3 = style_form.wind_spd3([row.bi_wind_speed_m]).iloc[0]
    if pd.isna(d8) or pd.isna(s3) or len(vc) == 0:
        res["vw_win"] = np.nan
    else:
        vw = vc[(vc["dir8"] == d8) & (vc["spd3"] == s3)]
        res["vw_win"] = (vw["win"].sum() + vc["win"].mean() * k["vw_win"]) / (len(vw) + k["vw_win"])
    used = [mine, a, vc]
    mx = max((u["date"].max() for u in used if len(u)), default=pd.NaT)
    return res, mx


def _brute_rel(race: pd.DataFrame) -> dict:
    """1レースの隣の艇との関係を、ループで素直に計算する。"""
    by = {int(r.course): r for r in race.sort_values("boat_no", ascending=False).itertuples()}
    out = {}
    for r in race.itertuples():
        c = int(r.course)
        i, o = by.get(c - 1), by.get(c + 1)
        g = lambda x, f: getattr(x, f) if x is not None else np.nan  # noqa: E731
        out[(r.boat_no, "rel_in_exst")] = r.bi_exhibit_st - g(i, "bi_exhibit_st")
        out[(r.boat_no, "rel_in_win")] = g(i, "sf_win")
        out[(r.boat_no, "rel_out_att")] = g(o, "sf_makuri") + g(o, "sf_mz")
        c23 = sum(np.nan_to_num(g(by.get(cc), "sf_sashi") + g(by.get(cc), "sf_makuri") + g(by.get(cc), "sf_mz"))
                  for cc in (2, 3))
        out[(r.boat_no, "race_c23_att")] = c23
        out[(r.boat_no, "race_c1_nige")] = g(by.get(1), "sf_nige")
    return out


def check() -> int:
    con = connect()
    df = load_all()
    k = json.loads((OUT / "k.json").read_text(encoding="utf-8"))
    h = style_form.load_history(con, EO.T.isoformat())
    rng = np.random.default_rng(7)
    ok = True
    va = df[df["race_date"] >= EO.V_START.isoformat()].reset_index(drop=True)
    # (a) 抜き取り300艇：素直な計算と一致し、使った過去走の日付がすべてレース日より前か
    idx = rng.choice(len(va), 300, replace=False)
    bad = mis = 0
    for row in va.iloc[idx].itertuples():
        ref, mx = _brute(h, row, k)
        if pd.notna(mx) and mx >= pd.Timestamp(row.race_date):
            bad += 1
        for name, v in ref.items():
            got = getattr(row, name)
            if not ((pd.isna(v) and pd.isna(got)) or (pd.notna(v) and pd.notna(got) and abs(float(v) - float(got)) < 1e-4)):
                mis += 1
                if mis <= 5:
                    log(f"  不一致 {row.race_id} 艇{row.boat_no} {name}: 素直={v} 本体={got}")
    log(f"(a) 抜き取り300艇: 使った過去走の日付がレース日以降={bad} / 素直な計算との不一致={mis}")
    ok &= bad == 0 and mis == 0
    # (a2) 隣の艇との関係：抜き取り100レースをループで計算し直して一致するか
    rids = rng.choice(va["race_id"].unique(), 100, replace=False)
    mis = 0
    for rid in rids:
        race = va[va["race_id"] == rid]
        ref = _brute_rel(race)
        for (b, name), v in ref.items():
            got = race.loc[race["boat_no"] == b, name].iloc[0]
            if not ((pd.isna(v) and pd.isna(got)) or (pd.notna(v) and pd.notna(got) and abs(float(v) - float(got)) < 1e-4)):
                mis += 1
                if mis <= 5:
                    log(f"  不一致 {rid} 艇{b} {name}: 素直={v} 本体={got}")
    log(f"(a2) 隣の艇との関係 抜き取り100レース: 不一致={mis}")
    ok &= mis == 0
    # (b) 未来（当日以降／翌日以降）の結果を消した履歴で作り直しても同じ値か（7日分）
    cols = ["race_id", "race_date", "venue_code", "toban", "course", "boat_no", "bi_wind_dir", "bi_wind_speed_m",
            "bi_exhibit_st", "f30_avg_st", "exhibition_time"]
    for cut in rng.choice(sorted(va["race_date"].unique()), 7, replace=False):
        day = df[df["race_date"] == cut]
        cutt = pd.Timestamp(cut)
        for name, hh in (("当日以降を削除", h[h["date"] < cutt]), ("翌日以降を削除", h[h["date"] <= cutt])):
            again = style_form.add_style(day[cols], hh, k)
            a, b = day[SF].to_numpy(float), again[SF].to_numpy(float)
            same = np.allclose(np.nan_to_num(a, nan=-999), np.nan_to_num(b, nan=-999), atol=1e-4)
            log(f"(b) {cut} {name}: 値が同じ={same}（{len(day)} 艇）")
            ok &= same
    log("リーク確認: " + ("合格" if ok else "不合格"))
    return 0 if ok else 1


# ---------------------------------------------------------------- 学習
def _params(seed, **kw):
    p = dict(PARAMS, num_threads=THREADS, seed=seed)
    p.update(kw)
    return p


def _ds(x, y, group=None, ref=None):
    cats = [c for c in CATS if c in x.columns]
    return lgb.Dataset(x, y, group=group, categorical_feature=cats, reference=ref, free_raw_data=False)


def _fit2(p, xtr, ytr, xva, yva, feval=None, group=None):
    """内側で本数を決め（早めの打ち切り）、その本数を返す。"""
    gtr = None if group is None else [group] * (len(xtr) // group)
    gva = None if group is None else [group] * (len(xva) // group)
    dtr = _ds(xtr, ytr, gtr)
    dva = _ds(xva, yva, gva, ref=dtr)
    m = lgb.train(p, dtr, num_boost_round=3000, valid_sets=[dva], feval=feval,
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)])
    return m.best_iteration


def _full(p, x, y, rounds, group=None):
    g = None if group is None else [group] * (len(x) // group)
    return lgb.train(p, _ds(x, y, g), num_boost_round=rounds)


def train_one(name, seed, df):
    path = OUT / f"res_{name}_s{seed}.pkl"
    if path.exists():
        log(f"{name} 種{seed}: 保存済み（飛ばす）")
        return
    d = df["race_date"]
    tr = df[(d >= EO.A_START.isoformat()) & (d <= EO.A_END.isoformat())]
    itr, iva = tr[tr["race_date"] < EO.INNER_START.isoformat()], tr[tr["race_date"] >= EO.INNER_START.isoformat()]
    te = df[d >= EO.V_START.isoformat()]
    feats = BASE + SF if name == "F" else BASE
    t0 = time.time()
    log(f"{name} 種{seed}: 学習中…（特徴量 {len(feats)} 個）")
    res = {"name": name, "seed": seed, "feats": feats, "race_id": to_matrix(te, "race_id")[:, 0]}
    rank = lambda x: np.nan_to_num(x["res_rank"].to_numpy(float), nan=0)  # noqa: E731
    if name == "F":
        p = _params(seed)
        it = _fit2(p, itr[feats], itr["y_win"], iva[feats], iva["y_win"])
        m = _full(p, tr[feats], tr["y_win"], it)
        res["pw"] = m.predict(te[feats], num_threads=THREADS).reshape(-1, 6)
    elif name == "SM":
        p = _params(seed, objective=joint.softmax_obj(6), metric="None")
        it = _fit2(p, itr[feats], itr["y_win"], iva[feats], iva["y_win"], feval=joint.softmax_eval(6))
        m = _full(p, tr[feats], tr["y_win"], it)
        res["score"] = m.predict(te[feats], num_threads=THREADS).reshape(-1, 6)
    elif name == "PL":
        p = _params(seed, objective=joint.pl_obj, metric="None")
        it = _fit2(p, itr[feats], rank(itr), iva[feats], rank(iva), feval=joint.pl_eval)
        m = _full(p, tr[feats], rank(tr), it)
        res["score"] = m.predict(te[feats], num_threads=THREADS).reshape(-1, 6)
    elif name == "LR":
        rel = lambda x: np.select([rank(x) == 1, rank(x) == 2, rank(x) == 3], [3, 2, 1], 0)  # noqa: E731
        p = _params(seed, objective="lambdarank", metric="ndcg", eval_at=[3])
        it = _fit2(p, itr[feats], rel(itr), iva[feats], rel(iva), group=6)
        m = _full(p, tr[feats], rel(tr), it, group=6)
        res["score"] = m.predict(te[feats], num_threads=THREADS).reshape(-1, 6)
    else:  # ST2 / ST3
        stage = int(name[-1])
        g = 7 - stage
        xs = {}
        for key, part in (("itr", itr), ("iva", iva), ("tr", tr)):
            xs[key] = joint.stage_train_rows(part, part[feats], stage)
        sf = feats + joint.cond_cols(stage)
        p = _params(seed, objective=joint.softmax_obj(g), metric="None")
        it = _fit2(p, xs["itr"][0][sf], xs["itr"][1], xs["iva"][0][sf], xs["iva"][1], feval=joint.softmax_eval(g))
        m = _full(p, xs["tr"][0][sf], xs["tr"][1], it)
        del xs
        gc.collect()
        log(f"  {name}: 検証期間の全ての並びを予測中…")
        te_r = te.reset_index(drop=True)
        res[f"p{stage}"] = joint.stage_predict(m, te_r, te_r[feats], stage, THREADS).astype("float32")
    res["iterations"] = it
    res["model"] = m.model_to_string()
    with open(path, "wb") as f:
        pickle.dump(res, f)
    log(f"  {name} 種{seed}: 本数={it}（{time.time() - t0:.0f}秒）")


def train(names):
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_all() if "F" in names else load_base()
    for name in names:
        for seed in SEEDS:
            train_one(name, seed, df)
            gc.collect()
    log("学習おわり")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "train":
        sys.exit(train(sys.argv[2:] or ["F", "SM", "PL", "LR", "ST2", "ST3"]) or 0)
    sys.exit({"feat": feat, "check": check}[cmd]() or 0)
