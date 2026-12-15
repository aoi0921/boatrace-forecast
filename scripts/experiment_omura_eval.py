"""実験（2026-12-15）：大村（場コード24）。その2：基準の成績・大村の特徴・各案の比較（experiment_omura.py の後）。

検証1年（2025-12-08〜2026-12-07）を時系列で2つに分ける（ランダム分割・入れ替えはしない）。
  前半 〜2026-05-06：案 B の重み・案 C の選択・案 D の補正の値と大村だけのしきい値を決める
  後半 2026-05-07〜：評価（日を単位にしたブートストラップで95%区間）
安定性：前半をさらに大村の開催日の中央で前後に分け、それぞれで決めた値がそろうかを見る。

実行: .venv/Scripts/python.exe scripts/experiment_omura_eval.py   出力: models/experiments/omura/report.md, values.json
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
from boatrace import adjust, combos, config  # noqa: E402
from experiment_omura import FEAT_PKL, OMURA, OUT, T, V_START, VARIANTS  # noqa: E402
from train_model import payouts  # noqa: E402

FIT_END, EVAL_START = "2026-05-06", "2026-05-07"
LABELS = {bt: labs for bt, (_, labs) in combos.BET_TYPES.items()}
NAMES = {"nirenpuku": "2連複", "sanrenpuku": "3連複", "sanrentan": "3連単"}
GRID = np.round(np.arange(0.70, 1.705, 0.02), 2)
N_BOOT = 2000
COLS = ["race_id", "race_date", "venue_code", "boat_no", "course", "racer_class", "ex_time_rank", "st_rank",
        "motor_rank", "grade", "res_rank"]
L = []  # 報告の行


def log(m):
    print(m, flush=True)


def out(m=""):
    L.append(m)
    log(m)


# ---------------------------------------------------------------- 確率と採点
def raw_pair(r, pw):
    return combos.pair_from_win(pw) if r["method"] == "win" else combos.pair_from_top2(r["q"])


def probs(r, df, rows, adj=None, pw=None, pair=None):
    """rows（レースの真偽）について券種ごとの確率。adj＝補正（省略時はその案の C1b）。"""
    pw = r["pw"][rows] if pw is None else pw
    pair = raw_pair({"method": r["method"], "q": r["q"][rows]}, pw) if pair is None else pair
    sub = df[np.repeat(rows, 6)]
    pw, pair = adjust.apply(r["adjust"] if adj is None else adj, sub, pw, pair)
    tri = combos.trifecta_from_win(pw, *r["gamma"])
    return {"nirenpuku": pair, "sanrenpuku": combos.trio_from_trifecta(tri), "sanrentan": tri}


def score(p, mask):
    """レースごと：対数損失・1位の当否・正解の予測順位・1位の確率（mask＝正解の組。払戻のないレースは has=False）。"""
    s = {}
    for bt, pr in p.items():
        m = mask[bt]
        pc = np.where(m, pr, -1).max(1)
        s[bt] = {"loss": -np.log(np.clip((pr * m).sum(1), 1e-9, None)), "hit": m[np.arange(len(pr)), pr.argmax(1)],
                 "rank": 1 + (pr > pc[:, None]).sum(1), "maxp": pr.max(1), "has": m.any(1)}
    return s


def summ(s, th, sel=None):
    o = {}
    for bt, x in s.items():
        k = x["has"] if sel is None else (x["has"] & sel)
        rec = k & (x["maxp"] >= th[bt])
        o[bt] = {"n": int(k.sum()), "loss": x["loss"][k].mean(), "top1": x["hit"][k].mean(),
                 "top3": (x["rank"][k] <= 3).mean(), "rank": x["rank"][k].mean(),
                 "rec": int(rec.sum()), "share": rec.sum() / max(k.sum(), 1),
                 "rec_hit": x["hit"][rec].mean() if rec.any() else np.nan}
    return o


def boot(days, v, rng, ratio_den=None):
    """日を単位にしたブートストラップの95%区間（平均。ratio_den があれば合計の比）。"""
    ud, inv = np.unique(days, return_inverse=True)
    s = np.bincount(inv, v, minlength=len(ud))
    c = np.bincount(inv, ratio_den if ratio_den is not None else np.ones(len(v)), minlength=len(ud))
    idx = rng.integers(0, len(ud), (N_BOOT, len(ud)))
    m = s[idx].sum(1) / np.maximum(c[idx].sum(1), 1)
    return np.quantile(m, [0.025, 0.975])


# ---------------------------------------------------------------- 当てはめ（前半だけ）
def fit_b(pair, y):
    ll = {b: adjust.nll(adjust.power(pair, b), y) for b in GRID}
    return float(min(ll, key=ll.get))


def fit_a(pw, y, gamma):
    ll = {a: adjust.nll(combos.trifecta_from_win(adjust.power(pw, a), *gamma), y) for a in GRID}
    return float(min(ll, key=ll.get))


def fit_c1shift(df, pw, pair_raw, y, b):
    """大村の1コースのずらし（1着・2連複）。adjust.apply と同じ順（係数を掛けてから pair^b）で当てはめる。
    （2026-12-15 修正：以前は b 乗した後の確率で当てはめており、適用時に係数が b 倍の強さで効いていた）"""
    m1 = adjust.course1_mask(df).astype(float)
    ok = y["win"] >= 0
    d = adjust._golden(lambda s: adjust.nll(adjust.shift_win(pw[ok], s * m1[ok]), y["win"][ok]), -2, 2)
    e = adjust._golden(lambda s: adjust.nll(adjust.power(adjust._norm(pair_raw[ok] * adjust.pair_factor(s * m1[ok])), b),
                                            y["pair"][ok]), -2, 2)
    return d, e


def pick_th(maxp, hit, target):
    """前半の大村で、推奨の的中率が target 以上になる最小のしきい値（件数が最大）。"""
    for t in np.arange(0.05, 0.95, 0.005):
        sel = maxp >= t
        if sel.sum() < 20:
            break
        if hit[sel].mean() >= target:
            return round(float(t), 3)
    return round(float(np.quantile(maxp, 0.97)), 3)


# ---------------------------------------------------------------- 本体
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    R = {}
    for n in VARIANTS:
        with open(OUT / f"res_{n}.pkl", "rb") as f:
            R[n] = pickle.load(f)
    df = pd.read_pickle(FEAT_PKL)
    df = df[df["race_date"] >= V_START.isoformat()][COLS].reset_index(drop=True)
    rid = df["race_id"].to_numpy().reshape(-1, 6)[:, 0]
    assert (rid == R["base"]["race_id"]).all()
    date_ = df["race_date"].to_numpy().reshape(-1, 6)[:, 0]
    venue = df["venue_code"].to_numpy().reshape(-1, 6)[:, 0].astype(int)
    om = venue == OMURA
    early, late = date_ <= FIT_END, date_ >= EVAL_START
    pays = {bt: payouts(con, V_START.isoformat(), T.isoformat(), nm) for bt, (nm, _) in combos.BET_TYPES.items()}
    mask = {bt: np.array([[lab in pays[bt].get(r, {}) for lab in LABELS[bt]] for r in rid]) for bt in LABELS}
    y_all = adjust.outcomes(df)
    rng = np.random.default_rng(0)
    base = R["base"]
    TH = base["threshold"]
    allrows = np.ones(len(rid), bool)
    sb = score(probs(base, df, allrows), mask)

    out(f"# 実験：大村（場コード24）の精度を上げる\n\n検証 {V_START}〜{T}（前半〜{FIT_END}・後半{EVAL_START}〜）。"
        f"大村 {om.sum():,} レース（前半 {(om & early).sum():,}・後半 {(om & late).sum():,}）\n")
    out(f"base の設定：方式={base['method']} γ={base['gamma']} 補正={base['adjust']} しきい値={TH} 本数={base['iterations']}\n")

    # 1) 基準の成績
    out("## 1. 基準（base）の成績：大村と全場\n| 期間 | 範囲 | 券種 | レース | 対数損失 | 1位の的中 | 上位3組 | 正解の平均順位 | 推奨数 | 推奨の割合 | 推奨の的中 |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for pn, pm in (("1年", allrows), ("前半", early), ("後半", late)):
        for sn, sm in (("大村", om), ("全場", allrows), ("大村以外", ~om)):
            for bt, x in summ(sb, TH, pm & sm).items():
                out(f"| {pn} | {sn} | {NAMES[bt]} | {x['n']:,} | {x['loss']:.4f} | {x['top1']:.1%} | {x['top3']:.1%} | "
                    f"{x['rank']:.2f} | {x['rec']:,} | {x['share']:.1%} | {x['rec_hit']:.1%} |")
    # 場ごとの順位（1年・2連複）
    vl = pd.DataFrame({"v": venue, "l": sb["nirenpuku"]["loss"], "h": sb["nirenpuku"]["hit"], "k": sb["nirenpuku"]["has"]})
    vl = vl[vl["k"]].groupby("v").agg(loss=("l", "mean"), top1=("h", "mean"), n=("l", "size")).sort_values("loss")
    out(f"\n2連複の対数損失の小ささで大村は24場中 {list(vl.index).index(OMURA) + 1} 位（1年）。最良 {vl['loss'].min():.3f}・最悪 {vl['loss'].max():.3f}\n")
    characteristics(df, base, sb, om, allrows, mask, pays, rid)
    calibration(df, base, om, y_all)

    # 2) 案ごとの成績
    y = adjust.outcomes(df)
    res = {}  # 案名 → (score, th)
    for n in ("base", "A", "B3", "B10", "Conly", "Cft"):
        r = R[n]
        res[n] = (score(probs(r, df, allrows), mask), r["threshold"])
    # 案 D：base の確率に、大村だけの補正（前半で決める）
    vals = {}
    om_e = om & early
    sub_e = df[np.repeat(om_e, 6)]
    y_e = adjust.outcomes(sub_e)
    pw_e = base["pw"][om_e]
    pair_raw_e = raw_pair({"method": base["method"], "q": base["q"][om_e]}, pw_e)
    vals["D1b_b"] = fit_b(pair_raw_e, y_e["pair"])
    vals["D1a_a"] = fit_a(pw_e, y_e["tri"], base["gamma"])
    d, e = fit_c1shift(sub_e, pw_e, pair_raw_e, y_e, base["adjust"]["c1"]["b"])
    vals["D2"] = {"win": d, "pair": e}
    # D1b+D2：adjust.fit と同じ順（1コースのずらし → その上で b）。大村だけなので縮めない（k=0）
    both = adjust.fit(sub_e, pw_e, pair_raw_e, tuple(base["gamma"]), parts=("c2", "c1b"), k_venue=0.0)
    vals["D1b+D2"] = both
    out(f"\n## 2. 案 D の値（前半の大村で決定）：b={vals['D1b_b']}（全場の C1b は {base['adjust']['c1']['b']}）、"
        f"a={vals['D1a_a']}、1コースのずらし 1着={d:+.3f}・2連複={e:+.3f}\n")
    gb = base["adjust"]["c1"]["b"]
    dvar = {"D1b": {"c1": {"a": 1.0, "b": vals["D1b_b"]}},
            "D1a": {"c1": {"a": vals["D1a_a"], "b": gb}},
            "D2": {"c2": {"win": {str(OMURA): d}, "pair": {str(OMURA): e}}, "c1": {"a": 1.0, "b": gb}},
            "D1b+D2": both}
    for n, adj in dvar.items():
        p = probs(base, df, om, adj=adj)
        s = score(p, {bt: m[om] for bt, m in mask.items()})
        full = {bt: {k: np.zeros(len(rid), v.dtype) for k, v in x.items()} for bt, x in s.items()}
        for bt in s:
            for k in s[bt]:
                full[bt][k][om] = s[bt][k]
        res[n] = (full, TH)
    # 大村だけの推奨しきい値（D3）：前半の大村で、推奨の的中率が「全場の前半の推奨の的中率」以上になる最小値
    target = {bt: x["rec_hit"] for bt, x in summ(sb, TH, early).items()}
    th_om = {bt: pick_th(sb[bt]["maxp"][om_e & sb[bt]["has"]], sb[bt]["hit"][om_e & sb[bt]["has"]], target[bt]) for bt in LABELS}
    vals["D3_threshold"], vals["D3_target"] = th_om, target
    res["D3"] = (sb, th_om)
    out(f"案 D3（大村だけの推奨しきい値）：目標＝全場の前半の推奨の的中率 {', '.join(f'{NAMES[b]} {t:.1%}' for b, t in target.items())} "
        f"→ しきい値 {th_om}（全場は {TH}）\n")

    # 前半での選択（B の重み・C の型）
    out("### 前半（大村）での各案の対数損失（重み・型の選択に使う）\n| 案 | 2連複 | 3連複 | 3連単 | 3券種の平均 |\n|---|---|---|---|---|")
    pick = {}
    for n in res:
        x = summ(res[n][0], res[n][1], om & early)
        pick[n] = np.mean([x[bt]["loss"] for bt in LABELS])
        out(f"| {n} | " + " | ".join(f"{x[bt]['loss']:.4f}" for bt in LABELS) + f" | {pick[n]:.4f} |")
    bsel = min(("B3", "B10"), key=pick.get)
    csel = min(("Conly", "Cft"), key=pick.get)
    vals["B_selected"], vals["C_selected"] = bsel, csel
    out(f"\n前半で選んだ：B → {bsel}、C → {csel}\n")

    # 後半の評価
    out("## 3. 後半（大村）の成績\n| 案 | 券種 | 対数損失 | 差（案−base） | 95%区間 | 1位の的中 | 差 | 95%区間 | 正解の平均順位 | しきい値 | 推奨数 | 推奨の的中 |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    om_l = om & late
    days_l = date_
    for n in res:
        s, th = res[n]
        x = summ(s, th, om_l)
        for bt in LABELS:
            k = om_l & s[bt]["has"] & sb[bt]["has"]
            dl = s[bt]["loss"][k] - sb[bt]["loss"][k]
            dh = s[bt]["hit"][k].astype(float) - sb[bt]["hit"][k]
            cl, ch = boot(days_l[k], dl, rng), boot(days_l[k], dh, rng)
            out(f"| {n} | {NAMES[bt]} | {x[bt]['loss']:.4f} | {dl.mean():+.4f} | [{cl[0]:+.4f}, {cl[1]:+.4f}] | "
                f"{x[bt]['top1']:.1%} | {dh.mean():+.1%} | [{ch[0]:+.1%}, {ch[1]:+.1%}] | {x[bt]['rank']:.2f} | "
                f"{th[bt]:.3f} | {x[bt]['rec']} | {x[bt]['rec_hit']:.1%} |")
    # 推奨の的中率の区間（base と D3）
    out("\n### 後半（大村）の推奨の的中率と95%区間（日単位ブートストラップ）\n| 券種 | しきい値 | 推奨数 | 的中率 | 95%区間 |\n|---|---|---|---|---|")
    for lab, th in (("全場のしきい値", TH), ("大村だけのしきい値（D3）", th_om)):
        for bt in LABELS:
            sel = om_l & sb[bt]["has"] & (sb[bt]["maxp"] >= th[bt])
            ci = boot(days_l[sel], sb[bt]["hit"][sel].astype(float), rng) if sel.any() else (np.nan, np.nan)
            out(f"| {NAMES[bt]}（{lab}） | {th[bt]:.3f} | {sel.sum()} | {sb[bt]['hit'][sel].mean():.1%} | [{ci[0]:.1%}, {ci[1]:.1%}] |")

    # 大村以外への影響（全場に効く案 A・B）
    out("\n## 4. 大村以外（後半）への影響\n| 案 | 券種 | 対数損失の差 | 95%区間 | 1位の的中の差 |\n|---|---|---|---|---|")
    for n in ("A", "B3", "B10"):
        s = res[n][0]
        for bt in LABELS:
            k = ~om & late & s[bt]["has"]
            dl = s[bt]["loss"][k] - sb[bt]["loss"][k]
            cl = boot(days_l[k], dl, rng)
            out(f"| {n} | {NAMES[bt]} | {dl.mean():+.4f} | [{cl[0]:+.4f}, {cl[1]:+.4f}] | "
                f"{(s[bt]['hit'][k].astype(float) - sb[bt]['hit'][k]).mean():+.2%} |")
    out("\n大村以外の23場で、後半の2連複の対数損失が base より悪くなった場の数（差が +0.005 を超えた場の数）：")
    for n in ("A", "B3", "B10"):
        s = res[n][0]["nirenpuku"]
        k = ~om & late & s["has"]
        dv = pd.Series(s["loss"][k] - sb["nirenpuku"]["loss"][k]).groupby(venue[k]).mean()
        out(f"- {n}：{(dv > 0).sum()}場（{(dv > 0.005).sum()}場）。最も悪化 {dv.idxmax()}場 {dv.max():+.4f}・最も改善 {dv.idxmin()}場 {dv.min():+.4f}")

    stability(df, base, R, res, sb, om, early, date_, mask, th_om, target, vals)
    breakdown(df, res, sb, om_l, vals)
    importance(R["A"])
    (OUT / "values.json").write_text(json.dumps(vals, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    (OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"保存 {OUT / 'report.md'}")


# ---------------------------------------------------------------- 大村の特徴
def characteristics(df, base, sb, om, allrows, mask, pays, rid):
    c = df["course"].to_numpy().reshape(-1, 6)
    rk = df["res_rank"].to_numpy().reshape(-1, 6)
    out("## 大村の特徴（検証1年、予定コース＝展示進入）\n| コース | 大村 1着率 | 全国 1着率 | 大村 2着以内率 | 全国 2着以内率 |\n|---|---|---|---|---|")
    for k in range(1, 7):
        row = []
        for sm in (om, ~om):
            m = (c == k) & sm[:, None]
            row.append(((rk == 1) & m).sum() / m.sum())
            row.append((np.isin(rk, [1, 2]) & m).sum() / m.sum())
        out(f"| {k} | {row[0]:.1%} | {row[2]:.1%} | {row[1]:.1%} | {row[3]:.1%} |")
    p2 = np.array([pays["nirenpuku"].get(r, {}) for r in rid], dtype=object)
    amt = np.array([max(x.values()) if x else np.nan for x in p2], dtype=float)
    for sn, sm in (("大村", om), ("大村以外", ~om)):
        a = amt[sm & ~np.isnan(amt)]
        fav = (sb["nirenpuku"]["rank"][sm & sb["nirenpuku"]["has"]] == 1).mean()
        out(f"- {sn}：2連複の払戻の中央値 {np.median(a):.0f}円、1000円以上の割合 {(a >= 1000).mean():.1%}、"
            f"予測1位の組が正解 {fav:.1%}、正解が予測6位以下 {(sb['nirenpuku']['rank'][sm & sb['nirenpuku']['has']] >= 6).mean():.1%}")
    out("")


def calibration(df, base, om, y):
    """予測（補正後）と実際のずれ：艇ごとの1着確率・2着以内確率の平均と実際の割合（検証1年）。"""
    allrows = np.ones(len(om), bool)
    p = probs(base, df, allrows)
    pw = combos.trifecta_from_win  # noqa: F841（読みやすさのため）
    win_p = np.zeros((len(om), 6))
    for k, (i, _, _) in enumerate(combos.PERMS):
        win_p[:, i] += p["sanrentan"][:, k]
    top2_p = np.zeros((len(om), 6))
    for k, (i, j) in enumerate(combos.PAIRS):
        top2_p[:, i] += p["nirenpuku"][:, k]
        top2_p[:, j] += p["nirenpuku"][:, k]
    rk = df["res_rank"].to_numpy().reshape(-1, 6)
    ok = np.repeat(((y["win"] >= 0))[:, None], 6, 1)
    t = pd.DataFrame({"om": np.repeat(om, 6), "ok": ok.ravel(), "pw": win_p.ravel(), "p2": top2_p.ravel(),
                      "w": (rk == 1).ravel(), "t2": np.isin(rk, [1, 2]).ravel(),
                      "course": df["course"].to_numpy(), "class": df["racer_class"].fillna("?").to_numpy(),
                      "ex": df["ex_time_rank"].fillna(0).to_numpy(), "st": df["st_rank"].fillna(0).to_numpy()})
    t = t[t["ok"]]
    out("## モデルのずれ（検証1年、艇ごと。予測＝補正後の確率の平均、実際＝割合。差＝実際−予測、±は2×標準誤差）")
    for key, lab in (("course", "コース"), ("class", "級別"), ("ex", "展示タイム順位"), ("st", "展示ST順位")):
        out(f"\n| {lab} | 大村 艇数 | 大村 1着 予測 | 実際 | 差 | 大村 2着以内 予測 | 実際 | 差 | 全場 1着の差 | 全場 2着以内の差 |\n|---|---|---|---|---|---|---|---|---|---|")
        for v, g in t.groupby(key):
            o, a = g[g["om"]], g[~g["om"]]
            if len(o) < 30:
                continue
            se_w = 2 * np.sqrt(o["w"].mean() * (1 - o["w"].mean()) / len(o))
            se_2 = 2 * np.sqrt(o["t2"].mean() * (1 - o["t2"].mean()) / len(o))
            out(f"| {v} | {len(o):,} | {o['pw'].mean():.1%} | {o['w'].mean():.1%} | {o['w'].mean() - o['pw'].mean():+.1%}±{se_w:.1%} | "
                f"{o['p2'].mean():.1%} | {o['t2'].mean():.1%} | {o['t2'].mean() - o['p2'].mean():+.1%}±{se_2:.1%} | "
                f"{a['w'].mean() - a['pw'].mean():+.1%} | {a['t2'].mean() - a['p2'].mean():+.1%} |")
    # 本命（1着確率が最大の艇）の確率帯ごと
    fav = t.assign(r=np.repeat(np.arange(len(om)), 6)[t.index]).copy()
    out("\n| 本命の1着確率の帯 | 大村 レース | 予測 | 実際 | 全場 予測 | 実際 |\n|---|---|---|---|---|---|")
    fv = fav.loc[fav.groupby("r")["pw"].idxmax()]
    fv["bin"] = pd.cut(fv["pw"], [0, .3, .4, .5, .6, .7, .8, 1])
    for b, g in fv.groupby("bin", observed=True):
        o, a = g[g["om"]], g
        out(f"| {b} | {len(o)} | {o['pw'].mean():.1%} | {o['w'].mean():.1%} | {a['pw'].mean():.1%} | {a['w'].mean():.1%} |")
    out("")


# ---------------------------------------------------------------- 安定性
def stability(df, base, R, res, sb, om, early, date_, mask, th_om, target, vals):
    e_days = np.unique(date_[om & early])
    split = e_days[len(e_days) // 2]
    out(f"\n## 5. 安定性（前半の大村を {split} より前／以後に分け、それぞれで決めた値）\n| 値 | 前半全体 | 前の部分 | 後の部分 |\n|---|---|---|---|")
    st = {}
    for part, sel in (("前", om & early & (date_ < split)), ("後", om & early & (date_ >= split))):
        sub = df[np.repeat(sel, 6)]
        y = adjust.outcomes(sub)
        pw = base["pw"][sel]
        pr = raw_pair({"method": base["method"], "q": base["q"][sel]}, pw)
        d, e = fit_c1shift(sub, pw, pr, y, base["adjust"]["c1"]["b"])
        th = {bt: pick_th(sb[bt]["maxp"][sel & sb[bt]["has"]], sb[bt]["hit"][sel & sb[bt]["has"]], target[bt]) for bt in LABELS}
        loss = {n: np.mean([res[n][0][bt]["loss"][sel & res[n][0][bt]["has"]].mean() for bt in LABELS]) for n in res}
        st[part] = {"b": fit_b(pr, y["pair"]), "a": fit_a(pw, y["tri"], base["gamma"]), "d": d, "e": e, "th": th,
                    "loss": loss, "n": int(sel.sum())}
    out(f"| レース数 | {(om & early).sum()} | {st['前']['n']} | {st['後']['n']} |")
    out(f"| D1b の b | {vals['D1b_b']} | {st['前']['b']} | {st['後']['b']} |")
    out(f"| D1a の a | {vals['D1a_a']} | {st['前']['a']} | {st['後']['a']} |")
    out(f"| D2 1コース 1着のずらし | {vals['D2']['win']:+.3f} | {st['前']['d']:+.3f} | {st['後']['d']:+.3f} |")
    out(f"| D2 1コース 2連複の係数 | {vals['D2']['pair']:+.3f} | {st['前']['e']:+.3f} | {st['後']['e']:+.3f} |")
    for bt in LABELS:
        out(f"| D3 しきい値 {NAMES[bt]} | {th_om[bt]} | {st['前']['th'][bt]} | {st['後']['th'][bt]} |")
    out("\n| 案 | 前の部分 3券種平均の対数損失（base との差） | 後の部分（base との差） |\n|---|---|---|")
    for n in res:
        out(f"| {n} | {st['前']['loss'][n]:.4f}（{st['前']['loss'][n] - st['前']['loss']['base']:+.4f}） | "
            f"{st['後']['loss'][n]:.4f}（{st['後']['loss'][n] - st['後']['loss']['base']:+.4f}） |")
    vals["stability"] = st


def breakdown(df, res, sb, om_l, vals):
    """後半の大村：勝った艇の進入コース別・グレード別の2連複の対数損失（base と前半で選んだ案）。"""
    c = df["course"].to_numpy().reshape(-1, 6)
    rk = df["res_rank"].to_numpy().reshape(-1, 6)
    wc = np.where((rk == 1).any(1), c[np.arange(len(c)), np.argmax(rk == 1, 1)], 0)
    gr = df["grade"].astype(str).to_numpy().reshape(-1, 6)[:, 0]
    names = ["A", vals["B_selected"], vals["C_selected"], "D1b", "D2"]
    out("\n## 6. 後半・大村の内訳（2連複の対数損失、base と各案の差）\n| 区分 | レース | base | " + " | ".join(names) + " |\n|---|---|---|" + "---|" * len(names))
    for lab, key in (("1着の進入コース", wc), ("グレード", gr)):
        for v in np.unique(key[om_l]):
            k = om_l & (key == v) & sb["nirenpuku"]["has"]
            if k.sum() < 20:
                continue
            b = sb["nirenpuku"]["loss"][k].mean()
            out(f"| {lab} {v} | {k.sum()} | {b:.3f} | " + " | ".join(
                f"{res[n][0]['nirenpuku']['loss'][k].mean() - b:+.3f}" for n in names) + " |")


def importance(r):
    from boatrace import venue_form
    out("\n## 7. 案 A：寄与（gain の割合）")
    for name in ("win", "top2"):
        b = lgb.Booster(model_str=r[f"{name}_model"])
        imp = pd.Series(b.feature_importance("gain"), index=b.feature_name())
        imp = imp / imp.sum()
        vf = imp[venue_form.VENUE_FEATURES].sort_values(ascending=False)
        out(f"- {name}：場の特徴量の合計 {vf.sum():.1%}。上位 " + ", ".join(f"{k} {v:.1%}" for k, v in vf.head(5).items())
            + f"／全体の上位5 " + ", ".join(f"{k} {v:.1%}" for k, v in imp.sort_values(ascending=False).head(5).items()))


if __name__ == "__main__":
    main()
