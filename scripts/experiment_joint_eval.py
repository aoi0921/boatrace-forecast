"""実験（2026-12-15）：勝ち方の型・隣の艇との関係／6艇を同時に比べるモデル。その2：比較（experiment_joint.py train の後）。

検証1年を時系列で2つに分ける：前半 〜2026-05-06 で確率の作り方の値（γ・割引・b・温度）と推奨しきい値（約15%）を決め、
後半 2026-05-07〜 で評価する。base も同じく前半で決め直す（比べ方をそろえるため）。本番の手順（学習期間の最後の半年で
決めた値）の base も参考に並べる。乱数の種3つ（42・1・2）の平均で比べ、差の95%区間は日を単位にしたブートストラップ。

1着の確率の出どころ（source）
  base（2値。今の本番と同じ）／F（base＋勝ち方の型・隣の艇）／SM（ソフトマックス）／PL（Plackett–Luce）／LR（lambdarank＋温度）
2着・3着の作り方（how）
  H   今の本番：2連複＝ハービル法→pair^b、3連単＝2着 p^γ2・3着 p^γ3 の割引
  HD  割引をそろえる：2連複も3連単と同じく2着を p^γ の割引で作る（γ は前半の2連複で決める）→pair^b
  HDb 本命の1着確率の高さで3つに分け、帯ごとに γ2・γ3（前半で決める）
  ST  段階型：P(i)×P(j|i)×P(k|i,j)（ST2・ST3 のモデル）→2連複は3連単から作り pair^b
実行: .venv/Scripts/python.exe scripts/experiment_joint_eval.py   出力: models/experiments/race_model/report.md
"""
import itertools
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
from boatrace import adjust, combos, config, joint  # noqa: E402
import experiment_joint as J  # noqa: E402
from experiment_omura import T, V_START  # noqa: E402
from experiment_omura_eval import boot  # noqa: E402
from train_model import GAMMA_GRID  # noqa: E402

FIT_END, EVAL_START = "2026-05-06", "2026-05-07"
LABELS = {bt: labs for bt, (_, labs) in combos.BET_TYPES.items()}
NAMES = {"nirenpuku": "2連複", "sanrenpuku": "3連複", "sanrentan": "3連単"}
BT = list(LABELS)
B_GRID = np.round(np.arange(0.50, 1.705, 0.02), 2)
SHARE = 0.15
N_ANA = 3
BASE_FILES = {42: "res_base.pkl", 1: "res_base_s1.pkl", 2: "res_base_s2.pkl"}
BANDS = {"nirenpuku": [0, .01, .02, .05, .1, .2, .3, 1.01], "sanrenpuku": [0, .005, .01, .02, .05, .1, .2, 1.01],
         "sanrentan": [0, .001, .002, .005, .01, .02, .05, 1.01]}
L = []


def out(m=""):
    L.append(m)
    print(m, flush=True)


# ---------------------------------------------------------------- 読み込み
def load_src(name, seed):
    if name == "base":
        with open(J.TIDE_OUT / BASE_FILES[seed], "rb") as f:
            r = pickle.load(f)
        return {"pw": r["pw"], "race_id": r["race_id"], "inner": r}
    with open(J.OUT / f"res_{name}_s{seed}.pkl", "rb") as f:
        r = pickle.load(f)
    return r


def norm(p):
    p = np.clip(p, 1e-9, None)
    return p / p.sum(1, keepdims=True)


# ---------------------------------------------------------------- 当てはめ（前半だけ）
def nll_idx(p, idx, rows):
    ok = rows & (idx >= 0)
    return float(-np.log(np.clip(p[ok, idx[ok]], 1e-9, None)).mean())


def fit_tau(score, y, rows):
    return adjust._golden(lambda t: nll_idx(joint.softmax(score, t), y["win"], rows), 0.05, 5.0)


def fit_gamma(pw, y, rows, grid=GAMMA_GRID):
    ll = {(a, b): nll_idx(combos.trifecta_from_win(pw[rows], a, b), y["tri"][rows], np.ones(rows.sum(), bool))
          for a in grid for b in grid}
    return min(ll, key=ll.get)


def fit_b(pair, y, rows):
    ll = {float(b): nll_idx(adjust.power(pair[rows], b), y["pair"][rows], np.ones(rows.sum(), bool)) for b in B_GRID}
    return min(ll, key=ll.get)


def fit_g2_pair(pw, y, rows):
    grid = np.round(np.arange(0.3, 1.21, 0.05), 2)
    ll = {float(g): nll_idx(joint.pair_from_tri(combos.trifecta_from_win(pw[rows], g, 1.0)), y["pair"][rows],
                            np.ones(rows.sum(), bool)) for g in grid}
    return min(ll, key=ll.get)


def band_of(pw, edges=(0.45, 0.65)):
    return np.digitize(pw.max(1), edges)


def build(pw, how, y, early, st=None):
    """1着確率 pw（合計1）と作り方 how から券種ごとの確率。値は前半（early）で決めて返す。"""
    par = {}
    if how == "ST":
        tri = joint.stage_trifecta(pw, st[0], st[1])
        pair0 = joint.pair_from_tri(tri)
    elif how == "HDb":
        bd = band_of(pw)
        gam = {b: fit_gamma(pw, y, early & (bd == b)) for b in range(3)}
        par["gamma_band"] = {int(k): list(v) for k, v in gam.items()}
        tri = joint.harville_disc_banded(pw, gam)
        pair0 = joint.pair_from_tri(tri)
    else:
        g = fit_gamma(pw, y, early)
        par["gamma"] = list(g)
        tri = combos.trifecta_from_win(pw, *g)
        if how == "H":
            pair0 = combos.pair_from_win(pw)
        else:  # HD
            g2 = fit_g2_pair(pw, y, early)
            par["gamma_pair"] = g2
            pair0 = joint.pair_from_tri(combos.trifecta_from_win(pw, g2, 1.0))
    b = fit_b(pair0, y, early)
    par["b"] = b
    return {"nirenpuku": adjust.power(pair0, b), "sanrenpuku": combos.trio_from_trifecta(tri), "sanrentan": tri}, par


# ---------------------------------------------------------------- 採点
def score(p, mask, early, late, pays_amt):
    """レースごとの対数損失・1位の当否・正解の順位・1位の確率・回収（1位の組・穴の候補3組）と、穴の当てはまりの集計。"""
    s = {}
    win_p = np.zeros((len(p["sanrentan"]), 6))
    for k, (i, _, _) in enumerate(combos.PERMS):
        win_p[:, i] += p["sanrentan"][:, k]
    fav = win_p.argmax(1)
    for bt, pr in p.items():
        m = mask[bt]
        pc = np.where(m, pr, -1).max(1)
        top1 = pr.argmax(1)
        has_fav = HAS_BOAT[bt][fav]                     # (n, 組) 本命を含む組
        ana_order = np.argsort(-np.where(has_fav, -1, pr), axis=1)[:, :N_ANA]
        amt = pays_amt[bt]
        rank_ = 1 + (pr > pc[:, None]).sum(1)
        x = {"loss": -np.log(np.clip((pr * m).sum(1), 1e-9, None)), "hit": m[np.arange(len(pr)), top1],
             "rank": rank_, "maxp": pr.max(1), "has": m.any(1),
             "ret1": amt[np.arange(len(pr)), top1], "ret_ana": np.take_along_axis(amt, ana_order, 1).sum(1),
             "ana_hit": np.take_along_axis(m, ana_order, 1).any(1)}
        x["th"] = float(np.quantile(x["maxp"][early & x["has"]], 1 - SHARE))
        # 穴の当てはまり：本命を含まない組／予測4位以下の組を確率の帯で（後半だけ集計して持つ）
        order_rank = np.argsort(np.argsort(-pr, axis=1), axis=1) + 1
        x["cal"] = {kind: _agg(pr, m, cm & late[:, None], BANDS[bt])
                    for kind, cm in (("nofav", ~has_fav), ("rank4", order_rank >= 4))}
        x["p_nofav"] = np.where(has_fav, 0, pr).sum(1)       # 本命を含まない組の確率の合計
        x["a_nofav"] = (m & ~has_fav).any(1)
        for c in ("loss", "maxp", "ret1", "ret_ana", "p_nofav"):
            x[c] = x[c].astype("float32")
        x["rank"] = x["rank"].astype("int16")
        s[bt] = x
    return s


def _agg(pr, m, cm, edges):
    """確率の帯ごとの (組の数, 予測の合計, 的中の数)。"""
    p, h = pr[cm], m[cm]
    b = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
    k = len(edges) - 1
    return np.stack([np.bincount(b, minlength=k), np.bincount(b, p, minlength=k), np.bincount(b, h, minlength=k)], 1)


def calib_table(S_list, bt, kind):
    """穴の当てはまり（後半）：種3つをまとめて数える。"""
    return BANDS[bt], sum(s[bt]["cal"][kind] for s in S_list)


# ---------------------------------------------------------------- 本体
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    cols = ["race_id", "race_date", "venue_code", "boat_no", "course", "grade", "res_rank"]
    full = pd.read_pickle(J.EO.FEAT_PKL)[cols]
    df = full[full["race_date"] >= V_START.isoformat()].reset_index(drop=True)
    del full
    rid = df["race_id"].to_numpy().reshape(-1, 6)[:, 0]
    n = len(rid)
    date_ = df["race_date"].to_numpy().reshape(-1, 6)[:, 0]
    early, late = date_ <= FIT_END, date_ >= EVAL_START
    y = adjust.outcomes(df)
    global HAS_BOAT
    HAS_BOAT = {bt: np.array([[str(b + 1) in lab.split("-") for lab in LABELS[bt]] for b in range(6)]) for bt in BT}
    mask, amt = {}, {}
    for bt, (nm, labs) in combos.BET_TYPES.items():
        pays = {}
        for r_, combo, a in con.execute("SELECT p.race_id, p.combo, p.amount FROM payouts p JOIN races r USING(race_id) "
                                        "WHERE p.bet_type=? AND r.race_date BETWEEN ? AND ?",
                                        (nm, V_START.isoformat(), T.isoformat())):
            pays.setdefault(r_, {})[combo] = a or 0
        li = {lab: k for k, lab in enumerate(labs)}
        mask[bt] = np.zeros((n, len(labs)), bool)
        amt[bt] = np.zeros((n, len(labs)))
        for i, r_ in enumerate(rid):
            for c, a in pays.get(r_, {}).items():
                if c in li:
                    mask[bt][i, li[c]] = True
                    amt[bt][i, li[c]] = a
    variants = [("base", "H"), ("base", "HD"), ("base", "HDb"), ("base", "ST"), ("F", "H"), ("SM", "H"), ("SM", "HD"),
                ("PL", "H"), ("PL", "HD"), ("LR", "H"), ("PL", "ST"), ("SM", "ST")]
    S, P = {}, {}
    for seed in J.SEEDS:
        st = None
        if (J.OUT / f"res_ST3_s{seed}.pkl").exists():
            p2, p3 = load_src("ST2", seed)["p2"], load_src("ST3", seed)["p3"]
            st = (p2.astype(float), p3.astype(float))
        cache = {}
        for src, how in variants:
            if how == "ST" and st is None:
                continue
            if src not in cache:
                try:
                    r = load_src(src, seed)
                except FileNotFoundError:
                    continue
                assert (r["race_id"] == rid).all()
                if src in ("base", "F"):
                    pw, extra = norm(r["pw"]), {}
                elif src == "LR":
                    tau = fit_tau(r["score"], y, early)
                    pw, extra = joint.softmax(r["score"], tau), {"tau": tau}
                else:
                    pw, extra = joint.softmax(r["score"]), {}
                cache[src] = (pw, extra, r)
            pw, extra, r = cache[src]
            probs, par = build(pw, how, y, early, st)
            key = f"{src}-{how}"
            S.setdefault(key, {})[seed] = score(probs, mask, early, late, amt)
            P.setdefault(key, {})[seed] = {**par, **extra, "iterations": r.get("iterations")}
            print(f"種{seed} {key} {P[key][seed]}", flush=True)
            if src == "base" and how == "H":  # 本番の手順（学習期間の最後の半年で決めた値）も参考に
                inn = r["inner"]
                pr = {"nirenpuku": adjust.power(combos.pair_from_win(pw), inn["adjust"]["c1"]["b"])}
                tri = combos.trifecta_from_win(pw, *inn["gamma"])
                pr.update({"sanrenpuku": combos.trio_from_trifecta(tri), "sanrentan": tri})
                sc = score(pr, mask, early, late, amt)
                for bt in BT:
                    sc[bt]["th"] = inn["threshold"][bt]
                S.setdefault("base-H(本番の手順)", {})[seed] = sc
                P.setdefault("base-H(本番の手順)", {})[seed] = {"gamma": inn["gamma"], "b": inn["adjust"]["c1"]["b"]}
    report(S, P, df, date_, early, late)


def avg(S, key, bt, f):
    return np.mean([f(s[bt]) for s in S[key].values()], axis=0)


def report(S, P, df, date_, early, late):
    rng = np.random.default_rng(0)
    ref = "base-H"
    keys = list(S)
    out(f"# 実験：勝ち方の型・隣の艇との関係／6艇を同時に比べるモデル\n\n検証 {V_START}〜{T}。前半〜{FIT_END}（値・しきい値を決める）・"
        f"後半{EVAL_START}〜（評価、{late.sum():,}レース）。数字は乱数の種3つ（42・1・2）の平均。差は案−{ref}（種3つの平均どうし）、"
        "95%区間は日単位ブートストラップ（2000回）。\n")
    out("## 前半で決めた値（種42）\n| 案 | 値 |\n|---|---|")
    for k in keys:
        out(f"| {k} | {P[k].get(42)} |")
    for bt in BT:
        out(f"\n## 後半・{NAMES[bt]}\n| 案 | 対数損失 | 差 | 95%区間 | 1位の的中 | 差 | 95%区間 | 上位3組 | 上位10組 | 正解の平均順位 | "
            "推奨の割合 | 推奨の的中 | 種ごとの対数損失 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        k0 = late & S[ref][42][bt]["has"]
        lb = avg(S, ref, bt, lambda x: x["loss"])[k0]
        hb = avg(S, ref, bt, lambda x: x["hit"].astype(float))[k0]
        for k in keys:
            lk = avg(S, k, bt, lambda x: x["loss"])[k0]
            hk = avg(S, k, bt, lambda x: x["hit"].astype(float))[k0]
            cl, ch = boot(date_[k0], lk - lb, rng), boot(date_[k0], hk - hb, rng)
            t3 = avg(S, k, bt, lambda x: (x["rank"] <= 3).astype(float))[k0].mean()
            t10 = avg(S, k, bt, lambda x: (x["rank"] <= 10).astype(float))[k0].mean()
            mr = avg(S, k, bt, lambda x: x["rank"].astype(float))[k0].mean()
            sh = np.mean([((s[bt]["maxp"] >= s[bt]["th"]) & k0).sum() / k0.sum() for s in S[k].values()])
            rh = np.mean([s[bt]["hit"][(s[bt]["maxp"] >= s[bt]["th"]) & k0].mean() for s in S[k].values()])
            each = "／".join(f"{s[bt]['loss'][k0].mean():.4f}" for s in S[k].values())
            out(f"| {k} | {lk.mean():.4f} | {(lk - lb).mean():+.4f} | [{cl[0]:+.4f}, {cl[1]:+.4f}] | {hk.mean():.2%} | "
                f"{(hk - hb).mean():+.2%} | [{ch[0]:+.2%}, {ch[1]:+.2%}] | {t3:.1%} | {t10:.1%} | {mr:.2f} | {sh:.1%} | {rh:.1%} | {each} |")
    ana(S, keys, late)
    breakdown(S, df, date_, late)
    importance()
    (J.OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"保存 {J.OUT / 'report.md'}")


def ana(S, keys, late):
    out("\n## 穴の当てはまり（後半）：本命（1着確率が最も高い艇）を含まない組について、確率の帯ごとの予測と実際\n"
        "（組の数は種3つ分の合計。比＝実際÷予測。1に近いほど確率が正しい）")
    show = [k for k in ("base-H", "base-H(本番の手順)", "base-HD", "base-ST", "F-H", "SM-H", "PL-H", "PL-HD", "LR-H", "PL-ST")
            if k in S]
    for bt in BT:
        edges = BANDS[bt]
        out(f"\n### {NAMES[bt]}（本命を含まない組）\n| 案 | " + " | ".join(
            f"{edges[i]:.3g}〜{edges[i + 1]:.3g}" for i in range(len(edges) - 1)) + " | 全体の比 |\n|---|" + "---|" * len(edges))
        for k in show:
            _, a = calib_table(list(S[k].values()), bt, "nofav")
            cells = [f"{a[i, 2] / a[i, 1]:.2f}（{a[i, 1] / max(a[i, 0], 1):.3f}→{a[i, 2] / max(a[i, 0], 1):.3f}）"
                     if a[i, 0] else "-" for i in range(len(a))]
            out(f"| {k} | " + " | ".join(cells) + f" | {a[:, 2].sum() / a[:, 1].sum():.3f} |")
        out(f"\n{NAMES[bt]}（予測4位以下の組）全体の比（実際÷予測）：" + "、".join(
            f"{k} {(lambda a: a[:, 2].sum() / a[:, 1].sum())(calib_table(list(S[k].values()), bt, 'rank4')[1]):.3f}"
            for k in show))
    out("\n### レース単位：本命を含まない組の確率の合計（予測）と、正解が本命を含まなかった割合（実際）。予測の帯ごと（後半、2連複）")
    out("| 案 | 〜20% | 20〜35% | 35〜50% | 50%〜 | 全体 予測→実際 |\n|---|---|---|---|---|---|")
    for k in show:
        cells = []
        pn = np.concatenate([s["nirenpuku"]["p_nofav"][late] for s in S[k].values()])
        an = np.concatenate([s["nirenpuku"]["a_nofav"][late] for s in S[k].values()])
        for lo, hi in ((0, .2), (.2, .35), (.35, .5), (.5, 1.01)):
            m = (pn >= lo) & (pn < hi)
            cells.append(f"{pn[m].mean():.1%}→{an[m].mean():.1%}（{m.sum() // 3:,}）" if m.any() else "-")
        out(f"| {k} | " + " | ".join(cells) + f" | {pn.mean():.1%}→{an.mean():.1%} |")
    out("\n## 内部の記録：回収率（後半、払戻÷購入。サイトには載せない）\n| 案 | 券種 | 1位の組を毎回 | 穴の候補3組を毎回 | 穴の候補の的中 |\n|---|---|---|---|---|")
    for k in show:
        for bt in BT:
            kk = late & S[k][42][bt]["has"]
            r1 = np.mean([s[bt]["ret1"][kk].sum() / (kk.sum() * 100) for s in S[k].values()])
            ra = np.mean([s[bt]["ret_ana"][kk].sum() / (kk.sum() * 100 * N_ANA) for s in S[k].values()])
            ah = np.mean([s[bt]["ana_hit"][kk].mean() for s in S[k].values()])
            out(f"| {k} | {NAMES[bt]} | {r1:.1%} | {ra:.1%} | {ah:.1%} |")


def breakdown(S, df, date_, late):
    c = df["course"].to_numpy().reshape(-1, 6)
    rk = df["res_rank"].to_numpy().reshape(-1, 6)
    wc = np.where((rk == 1).any(1), c[np.arange(len(c)), np.argmax(rk == 1, 1)], 0)
    gr = df["grade"].astype(str).to_numpy().reshape(-1, 6)[:, 0]
    venue = df["venue_code"].to_numpy().reshape(-1, 6)[:, 0].astype(int)
    ref = "base-H"
    for k in [k for k in S if k != ref and not k.startswith("base-H(")]:
        lab = f"\n## {k}（後半）：区分ごとの対数損失の差（{k}−{ref}、種3つの平均）\n| 区分 | レース | 2連複 | 3連複 | 3連単 |\n|---|---|---|---|---|"
        rows = []
        for name, key in (("1着の進入コース", wc), ("グレード", gr)):
            for v in np.unique(key[late]):
                kk = late & (key == v) & S[ref][42]["nirenpuku"]["has"] & S[ref][42]["sanrentan"]["has"]
                if kk.sum() < 100:
                    continue
                rows.append(f"| {name} {v} | {kk.sum():,} | " + " | ".join(
                    f"{(avg(S, k, bt, lambda x: x['loss']) - avg(S, ref, bt, lambda x: x['loss']))[kk].mean():+.4f}"
                    for bt in BT) + " |")
        kk = late & S[ref][42]["nirenpuku"]["has"] & S[ref][42]["sanrentan"]["has"]
        d2 = (avg(S, k, "nirenpuku", lambda x: x["loss"]) - avg(S, ref, "nirenpuku", lambda x: x["loss"]))[kk]
        d3 = (avg(S, k, "sanrentan", lambda x: x["loss"]) - avg(S, ref, "sanrentan", lambda x: x["loss"]))[kk]
        dv = pd.DataFrame({"v": venue[kk], "d2": d2, "d3": d3}).groupby("v").mean()
        out(lab)
        for r in rows:
            out(r)
        out(f"\n場ごと：2連複で改善 {(dv['d2'] < 0).sum()}場・悪化 {(dv['d2'] > 0).sum()}場（最も改善 {dv['d2'].idxmin()}場 "
            f"{dv['d2'].min():+.4f}・最も悪化 {dv['d2'].idxmax()}場 {dv['d2'].max():+.4f}）。3連単で改善 {(dv['d3'] < 0).sum()}場・"
            f"悪化 {(dv['d3'] > 0).sum()}場（最も悪化 {dv['d3'].idxmax()}場 {dv['d3'].max():+.4f}）")


def importance():
    out("\n## 寄与（F の1着モデルの gain の割合、種3つの平均）")
    imps = []
    for seed in J.SEEDS:
        p = J.OUT / f"res_F_s{seed}.pkl"
        if not p.exists():
            return
        with open(p, "rb") as f:
            b = lgb.Booster(model_str=pickle.load(f)["model"])
        imp = pd.Series(b.feature_importance("gain"), index=b.feature_name())
        imps.append(imp / imp.sum())
    imp = pd.concat(imps, axis=1).mean(1)
    rank = imp.rank(ascending=False)
    new = imp[J.SF].sort_values(ascending=False)
    out(f"- 新しい特徴量の合計 {new.sum():.1%}。上位：" + "、".join(
        f"{k} {v:.2%}（全体{int(rank[k])}位）" for k, v in new.head(10).items()))
    out("- 全体の上位10：" + "、".join(f"{k} {v:.1%}" for k, v in imp.sort_values(ascending=False).head(10).items()))


if __name__ == "__main__":
    main()
