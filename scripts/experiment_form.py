"""実験：「直近の調子」の特徴量（boatrace/form.py の FORM_FEATURES）を足すと精度が上がるか。

retrain.py の A（検証）と同じ期間・手順で、ベースライン（features.FEATURES）と改良案（＋FORM_FEATURES）を比べる。
  T＝払戻のある最新日 / 検証 T-1年+1日〜T / 学習 その前の2年 / 設定は学習期間の最後の半年で決める。
本番のファイル（features.py・retrain.py・train_model.py・models/ 直下）は変えない。
特徴量一覧の切り替えは、このプロセスの中だけで features.FEATURES を差し替えて行う（ファイルは書き換えない）。

実行:
  .venv/Scripts/python.exe scripts/experiment_form.py check   … リークの確認
  .venv/Scripts/python.exe scripts/experiment_form.py run     … 学習・比較（途中結果を保存し、再実行で続きから）
出力: models/experiments/form/
"""
import json
import pickle
import sqlite3
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from boatrace import combos, config, features, form  # noqa: E402
from retrain import (INNER_DAYS, LABELS, TRAIN_DAYS, VALID_DAYS, build_settings,  # noqa: E402
                     last_complete_day, score)
from train_model import all_probs, keep_full_races, payouts, to_matrix  # noqa: E402

OUT = config.MODEL_DIR / "experiments" / "form"
BASE_FEATURES = [f for f in features.FEATURES if f not in form.FORM_FEATURES]  # 採用前の一覧
VARIANTS = {"base": BASE_FEATURES, "form": BASE_FEATURES + form.FORM_FEATURES}


def log(msg):
    print(msg, flush=True)


def connect():
    return sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)


def periods(con):
    T = last_complete_day(con)
    v_start = T - timedelta(days=VALID_DAYS - 1)
    a_end = v_start - timedelta(days=1)
    a_start = a_end - timedelta(days=TRAIN_DAYS - 1)
    return T, v_start, a_start, a_end


# ---------------------------------------------------------------- リークの確認
def _brute(h: pd.DataFrame, row) -> tuple[dict, pd.Timestamp]:
    """1艇について、過去の走を素直にしぼり込んで特徴量を計算する（照合用）。使った走の最大日付も返す。"""
    d = pd.Timestamp(row.race_date)
    past = h[h["date"] < d]
    me = past[past["toban"] == row.toban]
    used = []

    def win(sub, days):
        return sub[sub["date"] >= d - pd.Timedelta(days=days)]

    w = win(me, 30); used.append(w)
    st = w[w["started"] == 1]
    res = {"f30_starts": len(st), "f30_top2_rate": st["top2"].mean() if len(st) else np.nan,
           "f30_avg_rank": w["res_rank"].mean() if w["fin"].sum() else np.nan}
    l10 = me[me["started"] == 1].sort_values(["date", "race_no"]).tail(10); used.append(l10)
    res["f10_top2_rate"] = l10["top2"].mean() if len(l10) else np.nan
    if pd.notna(row.meet_day):
        m = me[(me["venue_code"] == int(row.venue_code)) & (me["date"] >= d - pd.Timedelta(days=int(row.meet_day) - 1))]
        used.append(m)
        res["meet_starts"] = int(m["started"].sum())
    c = win(me, 180); c = c[c["res_course"] == row.course]; used.append(c)
    res["fc180_starts"] = int(c["started"].sum())
    mo = win(past[(past["venue_code"] == int(row.venue_code)) & (past["motor_no"] == row.motor_no)], 30); used.append(mo)
    res["m30_starts"] = int(mo["started"].sum())
    mx = max((u["date"].max() for u in used if len(u)), default=pd.NaT)
    return res, mx


def check() -> int:
    con = connect()
    T, v_start, a_start, _ = periods(con)
    s, e = (v_start - timedelta(days=40)).isoformat(), T.isoformat()
    log(f"確認用の特徴量を作成 {s}〜{e}")
    df = form.add_form(con, keep_full_races(features.build(con, s, e)))
    h = form.load_history(con, e)
    ok = True

    # (a) 抜き取り300艇：素直な計算と一致するか、使った過去走の日付がすべてレース日より前か
    rng = np.random.default_rng(0)
    sample = df.iloc[rng.choice(len(df), 300, replace=False)]
    bad_date = mismatch = 0
    for row in sample.itertuples():
        ref, mx = _brute(h, row)
        if pd.notna(mx) and mx >= pd.Timestamp(row.race_date):
            bad_date += 1
        for k, v in ref.items():
            got = getattr(row, k)
            if not ((pd.isna(v) and pd.isna(got)) or (pd.notna(v) and pd.notna(got) and abs(float(v) - float(got)) < 1e-9)):
                mismatch += 1
                if mismatch <= 5:
                    log(f"  不一致 {row.race_id} 艇{row.boat_no} {k}: 素直={v} 本体={got}")
    log(f"(a) 抜き取り300艇: 使った過去走の日付がレース日以降だった件数={bad_date} / 素直な計算との不一致={mismatch}")
    ok &= bad_date == 0 and mismatch == 0

    # (b) 未来を消した履歴（その日を含むそれ以降を全部消す／その日までを残す）で作り直しても同じ値になるか
    cols = form.FORM_FEATURES
    for cut in pd.to_datetime(rng.choice(sorted(df["race_date"].unique()[45:]), 5, replace=False)):
        day = df[df["race_date"] == cut.strftime("%Y-%m-%d")]
        for name, hh in (("当日以降を削除", h[h["date"] < cut]), ("翌日以降を削除", h[h["date"] <= cut])):
            again = form.add_form(con, day, history=hh)
            a, b = day[cols].to_numpy(float), again[cols].to_numpy(float)
            same = np.allclose(np.nan_to_num(a, nan=-999), np.nan_to_num(b, nan=-999))
            # 当日以降を削除した場合は、data_start が同じなので値も同じはず
            log(f"(b) {cut:%Y-%m-%d} {name}: 値が同じ={same}")
            ok &= same
    # NaN の割合（参考）
    log("欠損の割合（確認期間）: " + ", ".join(f"{c}={df[c].isna().mean():.1%}" for c in cols[:15]))
    log("リーク確認: " + ("合格" if ok else "不合格"))
    return 0 if ok else 1


# ---------------------------------------------------------------- 比較
def race_level(con, test, b, v_start, T) -> pd.DataFrame:
    """レースごとの対数損失・1位の的中（券種ごと）。日ごとの差の信頼区間と、場・コース別の集計に使う。"""
    ids = to_matrix(test, "race_id")[:, 0]
    probs = all_probs(test, b["win"], b["top2"], b["method"], *b["gamma"])
    rows = {"race_id": ids, "race_date": to_matrix(test, "race_date")[:, 0],
            "venue": to_matrix(test, "venue_code")[:, 0].astype(int),
            "grade": to_matrix(test, "grade")[:, 0].astype(str),
            "boat1_won": to_matrix(test, "y_win")[:, 0] == 1}
    out = pd.DataFrame(rows)
    for bt, labels in LABELS.items():
        pays = payouts(con, v_start.isoformat(), T.isoformat(), combos.BET_TYPES[bt][0])
        has = np.array([rid in pays for rid in ids])
        wm = np.array([[lab in pays.get(rid, {}) for lab in labels] for rid in ids])
        p = probs[bt]
        out[f"{bt}_ll"] = np.where(has, -np.log(np.clip((p * wm).sum(1), 1e-9, None)), np.nan)
        out[f"{bt}_hit1"] = np.where(has, wm[np.arange(len(ids)), p.argmax(1)], np.nan)
        out[f"{bt}_maxp"] = p.max(1)
    return out


def boot_ci(diff_by_day: pd.DataFrame, col: str, n_boot=2000, seed=0):
    """日を単位に復元抽出して、全期間の平均差（レース数で重み付け）の95%区間を出す。"""
    g = diff_by_day.groupby("race_date")
    s, n = g[col].sum().to_numpy(), g[col].count().to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), (n_boot, len(s)))
    bs = s[idx].sum(1) / n[idx].sum(1)
    return float(s.sum() / n.sum()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def run() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    con = connect()
    T, v_start, a_start, a_end = periods(con)
    log(f"T={T} / 学習 {a_start}〜{a_end} / 検証 {v_start}〜{T}")
    cache = OUT / "features.pkl"
    if cache.exists():
        df = pd.read_pickle(cache)
        log("特徴量はキャッシュから読み込み")
    else:
        log("特徴量を作成中（features.build → form.add_form）…")
        df = form.add_form(con, keep_full_races(features.build(con, a_start.isoformat(), T.isoformat())))
        df.to_pickle(cache)
    test = df[df["race_date"] >= v_start.isoformat()]

    results = {}
    for name, cols in VARIANTS.items():
        f_res = OUT / f"result_{name}.pkl"
        if f_res.exists():
            results[name] = pickle.loads(f_res.read_bytes())
            log(f"{name}: 保存済みの結果を使う")
            continue
        features.FEATURES = cols  # このプロセスの中だけの切り替え（ファイルは変えない）
        log(f"{name}: 学習（特徴量 {len(cols)} 個）")
        b = build_settings(con, df, a_start, a_end)
        s = score(con, test, b, b["method"], b["gamma"], b["threshold"], v_start, T)
        rl = race_level(con, test, b, v_start, T)
        imp = pd.Series(b["top2"].feature_importance("gain"), index=cols)
        imp_w = pd.Series(b["win"].feature_importance("gain"), index=cols)
        strip = lambda e: {k: v for k, v in e.items() if not k.startswith("_")}  # noqa: E731
        res = {"settings": {k: b[k] for k in ("method", "gamma", "threshold", "iterations", "train_range")},
               "ev": {bt: strip(e) for bt, e in s["ev"].items()}, "rec": s["rec"], "race": rl,
               "imp_top2": imp, "imp_win": imp_w}
        (OUT / f"win_{name}.txt").write_text(b["win"].model_to_string(), encoding="utf-8")
        (OUT / f"top2_{name}.txt").write_text(b["top2"].model_to_string(), encoding="utf-8")
        f_res.write_bytes(pickle.dumps(res))
        results[name] = res
    features.FEATURES = BASE_FEATURES
    report(results, T, v_start, a_start, a_end)
    return 0


def report(R, T, v_start, a_start, a_end):
    b, f = R["base"], R["form"]
    L = [f"# 実験：直近の調子の特徴量（form）", "",
         f"- 検証 {v_start}〜{T}（直近1年）/ 学習 {a_start}〜{a_end} / 設定は学習期間の最後の{INNER_DAYS}日で決定",
         f"- ベースライン：features.FEATURES（{len(VARIANTS['base'])}個）/ 改良案：＋FORM_FEATURES（{len(VARIANTS['form'])}個）", ""]
    for name, r in R.items():
        st = r["settings"]
        L.append(f"- {name}: 本数={st['iterations']} 方式={st['method']} γ={st['gamma']} しきい値={st['threshold']}")
    L += ["", "## 全レース", "| 券種 | 案 | レース | 対数損失 | 1位の的中 | 上位3組 | 上位10組 | 推奨の割合 | 推奨の的中 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for bt in LABELS:
        for name, r in R.items():
            e, rc = r["ev"][bt], r["rec"][bt]
            hit = f"{rc['hit_rate']:.1%}" if rc["hit_rate"] is not None else "-"
            L.append(f"| {combos.BET_TYPES[bt][0]} | {name} | {e['n']:,} | {e['logloss']:.4f} | {e['top1']:.2%} | "
                     f"{e['top3']:.2%} | {e['top10']:.2%} | {rc['share']:.1%} | {hit} |")
    # 日を単位にしたブートストラップの95%区間（改良案−ベースライン）
    m = b["race"].merge(f["race"], on=["race_id", "race_date", "venue", "grade", "boat1_won"], suffixes=("_b", "_f"))
    L += ["", "## 改良案−ベースライン の差（日を単位にしたブートストラップ95%区間）",
          "| 券種 | 対数損失の差（負＝改善） | 95%区間 | 1位の的中の差 | 95%区間 |", "|---|---|---|---|---|"]
    for bt in LABELS:
        m["d_ll"] = m[f"{bt}_ll_f"] - m[f"{bt}_ll_b"]
        m["d_hit"] = m[f"{bt}_hit1_f"] - m[f"{bt}_hit1_b"]
        a = boot_ci(m.dropna(subset=["d_ll"]), "d_ll")
        h = boot_ci(m.dropna(subset=["d_hit"]), "d_hit")
        L.append(f"| {combos.BET_TYPES[bt][0]} | {a[0]:+.4f} | [{a[1]:+.4f}, {a[2]:+.4f}] | {h[0]:+.2%} | "
                 f"[{h[1]:+.2%}, {h[2]:+.2%}] |")
    # 同じ割合で推奨したときの比較（推奨割合の違いを除くため、ベースラインの推奨数に合わせる）
    L += ["", "## 推奨の数をそろえた比較（各案で1位の確率が高い順に、ベースラインと同じ件数を推奨）",
          "| 券種 | 件数 | base 的中 | form 的中 |", "|---|---|---|---|"]
    for bt in LABELS:
        k = R["base"]["rec"][bt]["races"]
        mm = m.dropna(subset=[f"{bt}_hit1_b"])
        hb = mm.nlargest(k, f"{bt}_maxp_b")[f"{bt}_hit1_b"].mean()
        hf = mm.nlargest(k, f"{bt}_maxp_f")[f"{bt}_hit1_f"].mean()
        L.append(f"| {combos.BET_TYPES[bt][0]} | {k:,} | {hb:.1%} | {hf:.1%} |")
    # 寄与
    imp = f["imp_top2"] / f["imp_top2"].sum()
    impw = f["imp_win"] / f["imp_win"].sum()
    L += ["", "## 改良案の寄与（gain の割合）上位20", "| 特徴量 | 2着以内モデル | 1着モデル | 新規 |", "|---|---|---|---|"]
    for c in imp.sort_values(ascending=False).head(20).index:
        L.append(f"| {c} | {imp[c]:.1%} | {impw[c]:.1%} | {'○' if c in form.FORM_FEATURES else ''} |")
    L.append(f"\n新しい特徴量の寄与の合計：2着以内モデル {imp[form.FORM_FEATURES].sum():.1%} / 1着モデル "
             f"{impw[form.FORM_FEATURES].sum():.1%}")
    # 場・1号艇・グレード別（2連複・3連単の対数損失の差）
    for key, title, lab in (("boat1_won", "1号艇が勝ったか", {True: "1号艇が1着", False: "1号艇以外が1着"}),
                            ("grade", "グレード", None), ("venue", "場", config.VENUES)):
        L += ["", f"## {title}別（改良案−ベースライン。負＝改善）",
              "| 区分 | レース | 2連複 対数損失差 | 2連複 1位的中差 | 3連単 対数損失差 | 3連単 1位的中差 |", "|---|---|---|---|---|---|"]
        for k, g in m.groupby(key):
            name = lab.get(k, k) if lab else k
            L.append(f"| {name} | {len(g):,} | {(g['nirenpuku_ll_f'] - g['nirenpuku_ll_b']).mean():+.4f} | "
                     f"{(g['nirenpuku_hit1_f'] - g['nirenpuku_hit1_b']).mean():+.2%} | "
                     f"{(g['sanrentan_ll_f'] - g['sanrentan_ll_b']).mean():+.4f} | "
                     f"{(g['sanrentan_hit1_f'] - g['sanrentan_hit1_b']).mean():+.2%} |")
    text = "\n".join(L) + "\n"
    (OUT / "report.md").write_bytes(text.encode("utf-8"))
    summary = {n: {"ev": r["ev"], "rec": r["rec"], "settings": r["settings"]} for n, r in R.items()}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    sys.exit({"check": check, "run": run}[sys.argv[1]]())
