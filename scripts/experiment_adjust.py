"""実験（予想AI 段階3）：反省ノートから出た対策（確率の後からの補正、boatrace/adjust.py）を時系列で検証する。

本番モデル（models/win.txt・top2.txt・meta.json、学習 2023-11-07〜2025-11-06）は作り直さず、読むだけ。
その学習期間外の1年を時系列で2つに分ける（ランダム分割はしない。前後の入れ替えもしない）。
  補正を決める期間（前半）：FIT_START〜FIT_END … 補正の値・推奨しきい値（約15%）を決める
  評価する期間（後半）    ：EVAL_START〜EVAL_END … 最後に1回だけ評価する
C2 の縮め方 k は、前半の中をさらに時系列で分けて（前4か月で当てはめ→後2か月で採点）決める。
安定性：前半を2つ（前・後の3か月）に分け、それぞれで当てはめた値のぶれを見る。

実行:
  .venv/Scripts/python.exe scripts/experiment_adjust.py prep   … 特徴量と本番モデルの確率を作って保存（1回だけ）
  .venv/Scripts/python.exe scripts/experiment_adjust.py run    … 補正の当てはめ・比較（表を出力）
出力: models/experiments/adjust/
"""
import json
import pickle
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from boatrace import adjust, combos, config, features, predict  # noqa: E402
from train_model import evaluate, keep_full_races, payouts, pick_threshold_by_share, recommend_stats  # noqa: E402

FIT_START, FIT_END = "2025-11-07", "2026-05-06"
EVAL_START, EVAL_END = "2026-05-07", "2026-11-06"
STAB_SPLIT = "2026-02-06"          # 安定性：前半をこの日の前と後で分ける
K_INNER_SPLIT = "2026-03-07"       # C2 の k を決める：前半の中でこの日より前で当てはめ、以後で採点
K_GRID = [0, 100, 300, 1000, 3000]
SHARE = 0.15                       # 推奨：前半で全体の約15%になるしきい値（本番と同じ決め方）
N_BOOT = 1000
OUT = config.MODEL_DIR / "experiments" / "adjust"
CACHE = OUT / "cache.pkl"
KEEP_COLS = ["race_id", "race_date", "venue_code", "boat_no", "course", "ex_time_rank", "st_rank", "motor_rank",
             "grade", "res_rank"]
LABELS = {bt: labs for bt, (_, labs) in combos.BET_TYPES.items()}
VARIANTS = {"補正なし": (), "C1": ("c1",), "C1b": ("c1b",), "C2": ("c2",), "C3": ("c3",), "C1+C2": ("c1", "c2"),
            "C1+C3": ("c1", "c3"), "C1+C2+C3": ("c1", "c2", "c3"), "C1b+C3": ("c1b", "c3")}
# C1b（2連複だけ鋭くする）は、1回目の実行で C1 の a が3連複を少し悪くしたのを見て足した案（値は前半だけで決める）


def log(msg):
    print(msg, flush=True)


def connect():
    return sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)


# ---------------------------------------------------------------- 準備：特徴量と本番モデルの確率
def prep():
    OUT.mkdir(parents=True, exist_ok=True)
    con = connect()
    meta, boosters = predict.load_models()
    assert meta["train_range"][1] < FIT_START, "本番モデルの学習期間が補正の期間と重なっている"
    log(f"本番モデル：学習 {meta['train_range']} / 方式 {meta['method']} / gamma {meta['gamma']}")
    log("特徴量を作成中（1年分）…")
    df = keep_full_races(features.build(con, FIT_START, EVAL_END))
    X = df[meta["features"]]
    log(f"レース数 {len(df) // 6:,}。確率を計算中…")
    # predict.race_probs と同じ計算（取り込み処理と並行して動くので、スレッド数だけ抑える）
    pw = boosters["win"].predict(X, num_threads=2).reshape(-1, 6)
    q = boosters["top2"].predict(X, num_threads=2).reshape(-1, 6)
    pair = combos.pair_from_top2(q) if meta["method"] == "top2" else combos.pair_from_win(pw)
    pays = {bt: payouts(con, FIT_START, EVAL_END, name) for bt, (name, _) in combos.BET_TYPES.items()}
    with open(CACHE, "wb") as f:
        pickle.dump({"df": df[KEEP_COLS].copy(), "pw": pw, "pair": pair, "gamma": meta["gamma"],
                     "train_range": meta["train_range"], "pays": pays}, f)
    log(f"保存: {CACHE}")


# ---------------------------------------------------------------- 評価の道具
def probs_of(params, d, gamma):
    pw, pair = adjust.apply(params, d["df"], d["pw"], d["pair"])
    tri = combos.trifecta_from_win(pw, *gamma)
    return {"nirenpuku": pair, "sanrenpuku": combos.trio_from_trifecta(tri), "sanrentan": tri}


def per_race(race_ids, probs, pays, labels):
    """evaluate と同じ定義で、レースごとの対数損失と1位の組の当否（払戻のあるレースだけ）。"""
    keep = np.array([r in pays for r in race_ids])
    rid, p = race_ids[keep], probs[keep]
    win = np.array([[lab in pays[r] for lab in labels] for r in rid])
    loss = -np.log(np.clip((p * win).sum(1), 1e-9, None))
    hit = win[np.arange(len(rid)), p.argmax(1)]
    return rid, loss, hit


def subset(d, mask_race):
    rows = np.repeat(mask_race, 6)
    return {"df": d["df"][rows].reset_index(drop=True), "pw": d["pw"][mask_race], "pair": d["pair"][mask_race]}


def boot_ci(days, diff, rng):
    """日を単位にしたブートストラップ（日の中のレースはまとめて引く）で、平均の差の95%区間。"""
    ud, inv = np.unique(days, return_inverse=True)
    s, c = np.bincount(inv, diff), np.bincount(inv)
    idx = rng.integers(0, len(ud), (N_BOOT, len(ud)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return np.quantile(m, [0.025, 0.975])


# ---------------------------------------------------------------- 本体
def run():
    with open(CACHE, "rb") as f:
        c = pickle.load(f)
    df, gamma, pays = c["df"], c["gamma"], c["pays"]
    race_ids = df["race_id"].to_numpy().reshape(-1, 6)[:, 0]
    race_date = df["race_date"].to_numpy().reshape(-1, 6)[:, 0]
    allset = {"df": df, "pw": c["pw"], "pair": c["pair"]}
    fit_m = (race_date >= FIT_START) & (race_date <= FIT_END)
    eva_m = (race_date >= EVAL_START) & (race_date <= EVAL_END)
    fitset, evaset = subset(allset, fit_m), subset(allset, eva_m)
    # リーク確認：当てはめに渡すデータは評価期間より前だけ
    assert fitset["df"]["race_date"].max() <= FIT_END < EVAL_START
    log(f"前半 {fit_m.sum():,} レース / 後半 {eva_m.sum():,} レース")
    lines = [f"# 予想AI 段階3：補正の時系列検証\n\n本番モデル 学習 {c['train_range']} / gamma {gamma}\n"
             f"前半（補正を決める）{FIT_START}〜{FIT_END}：{fit_m.sum():,} レース / "
             f"後半（評価）{EVAL_START}〜{EVAL_END}：{eva_m.sum():,} レース\n"]

    # C2 の縮め方 k：前半の中で時系列に（前4か月で当てはめ → 後2か月で採点）
    fd = fitset["df"]["race_date"].to_numpy().reshape(-1, 6)[:, 0]
    a_set, b_set = subset(fitset, fd < K_INNER_SPLIT), subset(fitset, fd >= K_INNER_SPLIT)
    yb = adjust.outcomes(b_set["df"])
    k_ll = {}
    for k in K_GRID:
        p = adjust.fit(a_set["df"], a_set["pw"], a_set["pair"], gamma, parts=("c2",), k_venue=k)
        w, pr = adjust.apply(p, b_set["df"], b_set["pw"], b_set["pair"])
        k_ll[k] = adjust.nll(w, yb["win"]) + adjust.nll(pr, yb["pair"])
    k_best = min(k_ll, key=k_ll.get)
    log(f"C2 の k（前半の中で決定）: {k_best}  候補の損失 {k_ll}")
    lines.append(f"C2 の縮め方 k（前半内の時系列分割で決定）= {k_best}　候補ごとの（1着＋2連複）損失: "
                 + ", ".join(f"k={k}: {v:.5f}" for k, v in k_ll.items()) + "\n")

    params, ev, th, rec, rr = {}, {}, {}, {}, {}
    fit_ids = race_ids[fit_m]
    eva_ids = race_ids[eva_m]
    for name, parts in VARIANTS.items():
        params[name] = adjust.fit(fitset["df"], fitset["pw"], fitset["pair"], gamma, parts=parts, k_venue=k_best) \
            if parts else {}
        pf = probs_of(params[name], fitset, gamma)
        pe = probs_of(params[name], evaset, gamma)
        ev[name], th[name], rec[name], rr[name] = {}, {}, {}, {}
        for bt in LABELS:
            ef = evaluate(fit_ids, pf[bt], pays[bt], LABELS[bt])
            th[name][bt] = pick_threshold_by_share(ef["_maxp"], SHARE)
            ev[name][bt] = evaluate(eva_ids, pe[bt], pays[bt], LABELS[bt])
            rec[name][bt] = recommend_stats(ev[name][bt], th[name][bt])
            rr[name][bt] = per_race(eva_ids, pe[bt], pays[bt], LABELS[bt])
        log(f"{name}: " + " / ".join(f"{bt} {ev[name][bt]['logloss']:.4f}" for bt in LABELS))
    (OUT / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=1), encoding="utf-8")

    # 表1：評価期間の成績
    lines.append("\n## 評価期間（後半）の成績\n| 券種 | 案 | 対数損失 | 1位の的中 | 上位3組 | 上位10組 | しきい値 | 推奨の割合 | 推奨の的中 |"
                 "\n|---|---|---|---|---|---|---|---|---|")
    for bt in LABELS:
        for name in VARIANTS:
            e, r = ev[name][bt], rec[name][bt]
            lines.append(f"| {combos.BET_TYPES[bt][0]} | {name} | {e['logloss']:.4f} | {e['top1']:.2%} | {e['top3']:.2%} | "
                         f"{e['top10']:.2%} | {th[name][bt]:.3f} | {r['share']:.1%} | {r['hit_rate']:.1%} |")

    # 表2：補正なしとの差（日を単位にしたブートストラップ95%区間）
    rng = np.random.default_rng(0)
    day_of = dict(zip(race_ids, race_date))
    lines.append("\n## 補正なしとの差（評価期間、日単位ブートストラップ95%区間）\n| 案 | 券種 | 対数損失の差 | 95%区間 | 1位の的中の差 | 95%区間 |\n|---|---|---|---|---|---|")
    judge = {}
    for name in list(VARIANTS)[1:]:
        ok_ll, better = True, False
        for bt in LABELS:
            rid, l0, h0 = rr["補正なし"][bt]
            _, l1, h1 = rr[name][bt]
            days = np.array([day_of[r] for r in rid])
            dl, dh = l1 - l0, h1.astype(float) - h0
            cl, ch = boot_ci(days, dl, rng), boot_ci(days, dh, rng)
            lines.append(f"| {name} | {combos.BET_TYPES[bt][0]} | {dl.mean():+.4f} | [{cl[0]:+.4f}, {cl[1]:+.4f}] | "
                         f"{dh.mean():+.2%} | [{ch[0]:+.2%}, {ch[1]:+.2%}] |")
            ok_ll &= dl.mean() <= 0
            better |= dl.mean() < 0 or rec[name][bt]["hit_rate"] > rec["補正なし"][bt]["hit_rate"]
        judge[name] = ok_ll and better
    lines.append("\n採用の目安（3券種とも対数損失が補正なし以下、かつ 対数損失が下がる or 推奨の的中率が上がる）：")
    lines += [f"- {n}: {'満たす' if j else '満たさない'}" for n, j in judge.items()]

    # 推奨の件数をそろえた比較（補正なしの推奨件数と同じ数を、各案の確率の高い順に）
    lines.append("\n## 推奨の件数をそろえた的中率（評価期間、補正なしの推奨件数と同数）\n| 券種 | " +
                 " | ".join(VARIANTS) + " |\n|---|" + "---|" * len(VARIANTS))
    for bt in LABELS:
        n0 = rec["補正なし"][bt]["races"]
        vals = []
        for name in VARIANTS:
            e = ev[name][bt]
            top = np.argsort(-e["_maxp"], kind="stable")[:n0]
            vals.append(f"{e['_hit1'][top].mean():.1%}")
        lines.append(f"| {combos.BET_TYPES[bt][0]}（{n0:,}件） | " + " | ".join(vals) + " |")

    lines += params_tables(params)
    lines += stability(fitset, gamma, k_best)
    lines += calibration(evaset, params, gamma)
    lines += breakdown(evaset, rr, day_of, best_names=[n for n, j in judge.items() if j] or ["C1"])
    lines += leak_check(evaset, params["C1+C2+C3"])
    text = "\n".join(lines) + "\n"
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(text)


def params_tables(params):
    p = params["C1+C2+C3"]
    out = ["\n## 当てはめた値（前半）"]
    for name in list(VARIANTS)[1:]:
        q = params[name]
        s = []
        if "c1" in q:
            s.append(f"a={q['c1']['a']} b={q['c1']['b']}")
        if "c3" in q:
            s.append(f"C3 1着ずらし={q['c3']['win']:+.3f} 2連複係数={q['c3']['pair']:+.3f}")
        out.append(f"- {name}: " + ("、".join(s) if s else "（C2 は下の表）"))
    out.append("\nC2（C1+C2+C3 のもの。1コース艇の1着 logit のずらし・2連複の対数係数、縮めた後）\n| 場 | レース数 | 1着ずらし | 2連複係数 |\n|---|---|---|---|")
    for v, d in p["c2"]["win"].items():
        out.append(f"| {config.VENUES[int(v)]} | {p['c2']['n'][v]} | {d:+.3f} | {p['c2']['pair'][v]:+.3f} |")
    return out


def stability(fitset, gamma, k):
    """前半を前・後の約3か月に分け、それぞれで当てはめた値を並べる（前後の入れ替えはしない）。"""
    fd = fitset["df"]["race_date"].to_numpy().reshape(-1, 6)[:, 0]
    halves = {f"前半の前（〜{STAB_SPLIT}前）": fd < STAB_SPLIT, f"前半の後（{STAB_SPLIT}〜）": fd >= STAB_SPLIT,
              "前半全体": np.ones_like(fd, dtype=bool)}
    ps = {h: adjust.fit(*(lambda s: (s["df"], s["pw"], s["pair"]))(subset(fitset, m)), gamma,
                        parts=("c1", "c2", "c3"), k_venue=k) for h, m in halves.items()}
    ps1 = {h: adjust.fit(*(lambda s: (s["df"], s["pw"], s["pair"]))(subset(fitset, m)), gamma, parts=("c1",))
           for h, m in halves.items()}
    ps3 = {h: adjust.fit(*(lambda s: (s["df"], s["pw"], s["pair"]))(subset(fitset, m)), gamma, parts=("c3",))
           for h, m in halves.items()}
    out = ["\n## 安定性（前半を2つに分けて当てはめ）\n"
           "| 区間 | C1単独 a | C1単独 b（＝C1b の b） | C3単独 1着 | C3単独 2連複 | C1+C2+C3 の a | b | C3 1着 | C3 2連複 |\n"
           "|---|---|---|---|---|---|---|---|---|"]
    for h, p in ps.items():
        out.append(f"| {h} | {ps1[h]['c1']['a']} | {ps1[h]['c1']['b']} | {ps3[h]['c3']['win']:+.3f} | {ps3[h]['c3']['pair']:+.3f} | {p['c1']['a']} | {p['c1']['b']} | "
                   f"{p['c3']['win']:+.3f} | {p['c3']['pair']:+.3f} |")
    hs = list(halves)[:2]
    a, b = ps[hs[0]]["c2"]["win"], ps[hs[1]]["c2"]["win"]
    vs = sorted(set(a) & set(b), key=int)
    x, y = np.array([a[v] for v in vs]), np.array([b[v] for v in vs])
    out.append(f"\nC2（場ごとの1着ずらし）の前後の相関 {np.corrcoef(x, y)[0, 1]:.2f}、符号が一致した場 {int((np.sign(x) == np.sign(y)).sum())}/{len(vs)}")
    out.append("| 場 | 前の値 | 後の値 |\n|---|---|---|")
    out += [f"| {config.VENUES[int(v)]} | {a[v]:+.3f} | {b[v]:+.3f} |" for v in vs]
    return out


def calibration(evaset, params, gamma):
    """反省ノートの指摘が評価期間で直ったか：予測の平均と実際の割合（艇単位）。"""
    d = evaset["df"]
    rank = d["res_rank"].to_numpy(dtype=float).reshape(-1, 6)
    top2 = np.isin(rank, [1, 2])
    won = rank == 1
    venue = adjust.race_venue(d)
    m1 = adjust.course1_mask(d)
    mo = adjust.outside_good_mask(d)
    out = ["\n## 反省ノートの条件ごとの予測と実際（評価期間、艇単位）\n"
           "| 条件 | 艇数 | 実際 | 補正なし | C1 | C1b | C1+C2+C3 |\n|---|---|---|---|---|---|---|"]
    cols = {}
    for name in ("補正なし", "C1", "C1b", "C1+C2+C3"):
        pw, pair = adjust.apply(params[name], d, evaset["pw"], evaset["pair"])
        pw = pw / pw.sum(axis=1, keepdims=True)  # モデルの1着確率は各レースで合計1とは限らないので、比べる前にそろえる
        t2 =np.zeros_like(pw)
        for k, (i, j) in enumerate(combos.PAIRS):
            t2[:, i] += pair[:, k]
            t2[:, j] += pair[:, k]
        cols[name] = (pw, t2)
    fav = np.argmax(cols["補正なし"][0], axis=1)
    favm = np.zeros_like(m1)
    favm[np.arange(len(fav)), fav] = True
    conds = {"本命（補正なしの1着確率1位）の2着以内": (favm, "t2"), "4〜6コースで展示/ST/モーター2位以内の2着以内": (mo, "t2"),
             "4〜6コースで展示/ST/モーター2位以内の1着": (mo, "w")}
    for vname in ("児島", "戸田", "宮島"):
        v = [k for k, n in config.VENUES.items() if n == vname][0]
        conds[f"{vname}の1コースの1着"] = (m1 & (venue == v)[:, None], "w")
    for label, (m, kind) in conds.items():
        actual = (top2 if kind == "t2" else won)[m].mean()
        pred = [cols[n][1 if kind == "t2" else 0][m].mean() for n in ("補正なし", "C1", "C1b", "C1+C2+C3")]
        out.append(f"| {label} | {int(m.sum()):,} | {actual:.1%} | " + " | ".join(f"{x:.1%}" for x in pred) + " |")
    return out


def breakdown(evaset, rr, day_of, best_names):
    """良くなった所・悪くなった所：場・コース（1着艇の進入）・グレード別の2連複の対数損失の差。"""
    d = evaset["df"]
    info = pd.DataFrame({"race_id": d["race_id"].to_numpy().reshape(-1, 6)[:, 0],
                         "venue": adjust.race_venue(d),
                         "grade": d["grade"].astype(str).to_numpy().reshape(-1, 6)[:, 0]})
    rank = d["res_rank"].to_numpy(dtype=float).reshape(-1, 6)
    crs = d["course"].to_numpy(dtype=float).reshape(-1, 6)
    info["win_course"] = [int(crs[r][rank[r] == 1][0]) if (rank[r] == 1).sum() == 1 else 0 for r in range(len(rank))]
    info = info.set_index("race_id")
    out = []
    for name in best_names[:2]:
        for bt in (("nirenpuku",) if name.startswith("C1b") else ("nirenpuku", "sanrentan")):  # C1b は3連単を変えない
            rid, l0, _ = rr["補正なし"][bt]
            _, l1, _ = rr[name][bt]
            t = info.loc[rid].assign(diff=l1 - l0)
            out.append(f"\n## {name}：{combos.BET_TYPES[bt][0]}の対数損失の差（負＝改善）の内訳")
            for key, lab in (("venue", "場"), ("win_course", "1着艇の進入コース"), ("grade", "グレード")):
                g = t.groupby(key)["diff"].agg(["mean", "size"]).sort_values("mean")
                if key == "venue":
                    g.index = [config.VENUES[int(v)] for v in g.index]
                    show = pd.concat([g.head(4), g.tail(4)])
                    out.append(f"- {lab}（良い順の上下4つ）：" + "、".join(f"{i} {r['mean']:+.4f}({int(r['size'])})" for i, r in show.iterrows()))
                else:
                    out.append(f"- {lab}：" + "、".join(f"{i} {r['mean']:+.4f}({int(r['size'])})" for i, r in g.sort_index().iterrows()))
    return out


def leak_check(evaset, params):
    """apply が結果の列を使っていないこと：評価期間の着順を消して（空にして）も補正後の確率が同じか。"""
    d0 = evaset["df"]
    d1 = d0.copy()
    d1["res_rank"] = np.nan
    w0, p0 = adjust.apply(params, d0, evaset["pw"], evaset["pair"])
    w1, p1 = adjust.apply(params, d1, evaset["pw"], evaset["pair"])
    same = np.array_equal(w0, w1) and np.array_equal(p0, p1)
    return [f"\n## リーク確認\n- 当てはめに渡したデータの最終日 ≤ {FIT_END}（評価開始 {EVAL_START} より前）：assert で確認済み",
            f"- 評価期間の着順を空にしても apply の出力が同じ：{'一致' if same else '不一致'}"]


if __name__ == "__main__":
    {"prep": prep, "run": run}[sys.argv[1]]()
