"""実験（2026-12-15）：大村の潮位とコース別の着順の回数。その3：各案の比較（experiment_tide.py train の後）。

検証1年を時系列で2つに分ける（前回と同じ）。前半 〜2026-05-06 は案の選択だけに使い、後半 2026-05-07〜 で評価する。
95%区間は日を単位にしたブートストラップ（2000回）。安定性は、前半を前後に分けた2つと後半の3区間で差の向きを見る。
基準・各案とも win 方式（本番と同じ）。補正 C1b・γ・推奨しきい値は各案の学習期間の最後の半年で決めた値。
実行: .venv/Scripts/python.exe scripts/experiment_tide_eval.py   出力: models/experiments/omura_tide/report.md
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
from boatrace import combos, config, tide  # noqa: E402
import experiment_omura_eval as E  # noqa: E402
import experiment_tide as X  # noqa: E402
from experiment_omura import OMURA, T, V_START  # noqa: E402
from train_model import payouts  # noqa: E402

NAMES = E.NAMES
L = []


def out(m=""):
    L.append(m)
    print(m, flush=True)


def ci_row(s, sb, k, bt, days, rng):
    dl = s[bt]["loss"][k] - sb[bt]["loss"][k]
    dh = s[bt]["hit"][k].astype(float) - sb[bt]["hit"][k]
    cl, ch = E.boot(days[k], dl, rng), E.boot(days[k], dh, rng)
    return dl.mean(), cl, dh.mean(), ch


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    R = {}
    for n in X.VARIANTS:
        with open(X.OUT / f"res_{n}.pkl", "rb") as f:
            R[n] = pickle.load(f)
    full = X.load_all()
    df = full[full["race_date"] >= V_START.isoformat()].reset_index(drop=True)
    rid = df["race_id"].to_numpy().reshape(-1, 6)[:, 0]
    for r in R.values():
        assert (r["race_id"] == rid).all()
    date_ = df["race_date"].to_numpy().reshape(-1, 6)[:, 0]
    venue = df["venue_code"].to_numpy().reshape(-1, 6)[:, 0].astype(int)
    om = venue == OMURA
    early, late = date_ <= E.FIT_END, date_ >= E.EVAL_START
    e_days = np.unique(date_[early])
    split = e_days[len(e_days) // 2]
    e1, e2 = early & (date_ < split), early & (date_ >= split)
    pays = {bt: payouts(con, V_START.isoformat(), T.isoformat(), nm) for bt, (nm, _) in combos.BET_TYPES.items()}
    mask = {bt: np.array([[lab in pays[bt].get(r, {}) for lab in E.LABELS[bt]] for r in rid]) for bt in E.LABELS}
    allr = np.ones(len(rid), bool)
    S = {n: E.score(E.probs(r, df, allr), mask) for n, r in R.items()}
    sb = S["base"]
    rng = np.random.default_rng(0)
    lag = json.loads((X.OUT / "lag.json").read_text(encoding="utf-8"))["lag_h"]

    out(f"# 実験：大村の潮位と、選手のコース別の着順の回数（win 方式）\n\n検証 {V_START}〜{T}。前半〜{E.FIT_END}（案の選択のみ）・"
        f"後半{E.EVAL_START}〜（評価）。大村 {om.sum():,} レース（前半 {(om & early).sum():,}・後半 {(om & late).sum():,}）。"
        f"潮の lag={lag} 時間（学習期間の大村で選択）\n")
    out("## 各案の設定（学習期間の最後の半年で決めた値）\n| 案 | 特徴量の数 | 木の本数 | γ | 2連複の b | しきい値 2連複／3連複／3連単 |\n|---|---|---|---|---|---|")
    for n, r in R.items():
        th = r["threshold"]
        out(f"| {n} | {len(r['feats'])} | {r['iterations']['win']} | {r['gamma']} | {r['adjust'].get('c1', {}).get('b')} | "
            f"{th['nirenpuku']}／{th['sanrenpuku']}／{th['sanrentan']} |")

    # 前半での選択
    out("\n## 前半（選択用）：3券種の対数損失の平均と base との差\n| 案 | 大村 | 差 | 全場 | 差 |\n|---|---|---|---|---|")
    pick = {}
    for n in R:
        v = []
        for sm in (om & early, early):
            v.append(np.mean([S[n][bt]["loss"][sm & S[n][bt]["has"]].mean() for bt in E.LABELS]))
            v.append(v[-1] - np.mean([sb[bt]["loss"][sm & sb[bt]["has"]].mean() for bt in E.LABELS]))
        pick[n] = v
        out(f"| {n} | {v[0]:.4f} | {v[1]:+.4f} | {v[2]:.4f} | {v[3]:+.4f} |")
    sel_om = min((n for n in R if n != "base"), key=lambda n: pick[n][1])
    sel_all = min((n for n in R if n != "base"), key=lambda n: pick[n][3])
    out(f"\n前半で最も良い案：大村 → {sel_om}、全場 → {sel_all}\n")

    # 後半の成績
    for lab, sm in (("大村", om & late), ("全場", late), ("大村以外", ~om & late)):
        out(f"## 後半・{lab}\n| 案 | 券種 | レース | 対数損失 | 差（案−base） | 95%区間 | 1位の的中 | 差 | 95%区間 | 上位3組 | 上位10組 | "
            "推奨数 | 推奨の割合 | 推奨の的中 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for n in R:
            x = E.summ(S[n], R[n]["threshold"], sm)
            for bt in E.LABELS:
                k = sm & S[n][bt]["has"]
                dl, cl, dh, ch = ci_row(S[n], sb, k, bt, date_, rng)
                t10 = (S[n][bt]["rank"][k] <= 10).mean()
                out(f"| {n} | {NAMES[bt]} | {x[bt]['n']:,} | {x[bt]['loss']:.4f} | {dl:+.4f} | [{cl[0]:+.4f}, {cl[1]:+.4f}] | "
                    f"{x[bt]['top1']:.1%} | {dh:+.1%} | [{ch[0]:+.1%}, {ch[1]:+.1%}] | {x[bt]['top3']:.1%} | {t10:.1%} | "
                    f"{x[bt]['rec']:,} | {x[bt]['share']:.1%} | {x[bt]['rec_hit']:.1%} |")
        out("")
    # 推奨の的中の区間（大村・後半、2連複）
    out("### 後半・大村の推奨（2連複）の的中率と95%区間\n| 案 | 推奨数 | 的中率 | 95%区間 |\n|---|---|---|---|")
    for n in R:
        s = S[n]["nirenpuku"]
        k = om & late & s["has"] & (s["maxp"] >= R[n]["threshold"]["nirenpuku"])
        c = E.boot(date_[k], s["hit"][k].astype(float), rng)
        out(f"| {n} | {k.sum()} | {s['hit'][k].mean():.1%} | [{c[0]:.1%}, {c[1]:.1%}] |")

    # 安定性：3区間の差
    out(f"\n## 安定性：区間ごとの対数損失の差（案−base）。前半を {split} で前後に分けた2つと後半\n"
        "| 案 | 範囲 | 券種 | 前半の前 | 前半の後 | 後半 |\n|---|---|---|---|---|---|")
    for n in R:
        if n == "base":
            continue
        for lab, sm in (("大村", om), ("全場", allr)):
            for bt in E.LABELS:
                v = []
                for pm in (e1, e2, late):
                    k = sm & pm & S[n][bt]["has"]
                    v.append((S[n][bt]["loss"][k] - sb[bt]["loss"][k]).mean())
                out(f"| {n} | {lab} | {NAMES[bt]} | {v[0]:+.4f} | {v[1]:+.4f} | {v[2]:+.4f} |")

    seed_compare(R, S, om, late, date_, rng)
    tide_breakdown(df, R, S, om, late, date_)
    venue_breakdown(df, R, S, venue, late)
    importance(R)
    (X.OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"保存 {X.OUT / 'report.md'}")


def seed_compare(R, S, om, late, date_, rng):
    """学び直しの偶然のぶれを除くため、base と R を乱数の種3つ（42・1・2）の平均で比べる（後半）。
    各レースの対数損失・1位の当否を3つのモデルで平均してから差を取る。他の案は base の種3つの平均との差だけ示す。"""
    groups = {"base": ["base", "base_s1", "base_s2"], "R": ["R", "R_s1", "R_s2"]}
    if not all(n in S for g in groups.values() for n in g):
        return
    out("\n## 乱数の種3つの平均で比べる（後半。base＝種42・1・2、R＝同じ3つの種）\n"
        "| 範囲 | 券種 | base 平均 | 種による幅（最小〜最大） | R 平均 | 差 | 95%区間 | 1位の的中の差 | 他の案（種1つ）と base 平均の差：T1／T2／T12／ALL |\n|---|---|---|---|---|---|---|---|---|")
    for lab, sm in (("大村", om & late), ("全場", late), ("大村以外", ~om & late)):
        for bt in E.LABELS:
            k = sm & S["base"][bt]["has"]
            lb = np.mean([S[n][bt]["loss"][k] for n in groups["base"]], axis=0)
            lr = np.mean([S[n][bt]["loss"][k] for n in groups["R"]], axis=0)
            hb = np.mean([S[n][bt]["hit"][k] for n in groups["base"]], axis=0)
            hr = np.mean([S[n][bt]["hit"][k] for n in groups["R"]], axis=0)
            each = [S[n][bt]["loss"][k].mean() for n in groups["base"]]
            c = E.boot(date_[k], lr - lb, rng)
            others = "／".join(f"{S[n][bt]['loss'][k].mean() - lb.mean():+.4f}" for n in ("T1", "T2", "T12", "ALL"))
            out(f"| {lab} | {E.NAMES[bt]} | {lb.mean():.4f} | {min(each):.4f}〜{max(each):.4f} | {lr.mean():.4f} | "
                f"{(lr - lb).mean():+.4f} | [{c[0]:+.4f}, {c[1]:+.4f}] | {(hr - hb).mean():+.2%} | {others} |")


def tide_breakdown(df, R, S, om, late, date_):
    """大村（検証1年・後半）：潮の状態別の、1コース艇の1着の予測と実際、2連複の対数損失の差。"""
    st = df["tide_state"].to_numpy().reshape(-1, 6)[:, 0]
    c = df["course"].to_numpy().reshape(-1, 6)
    rk = df["res_rank"].to_numpy().reshape(-1, 6)
    i1 = np.argmax(c == 1, axis=1)
    has1 = (c == 1).any(1)
    act = (rk[np.arange(len(rk)), i1] == 1) & has1
    out("\n## 大村：潮の状態別の、1コース艇の1着（予測＝補正後の1着確率の平均）と2連複の対数損失の差（案−base）\n"
        "| 期間 | 潮の状態 | レース | 実際 | base 予測 | T1 予測 | T12 予測 | ALL 予測 | T1 差 | T12 差 | ALL 差 | R 差 |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    pred = {}
    for n in ("base", "T1", "T12", "ALL"):
        r = R[n]
        p = E.probs(r, df, np.ones(len(om), bool))["sanrentan"]
        w = np.zeros((len(om), 6))
        for k, (i, _, _) in enumerate(combos.PERMS):
            w[:, i] += p[:, k]
        pred[n] = w[np.arange(len(w)), i1]
    for pn, pm in (("検証1年", np.ones(len(om), bool)), ("後半", late)):
        for s in range(4):
            k = om & pm & (st == s) & has1 & S["base"]["nirenpuku"]["has"]
            b = S["base"]["nirenpuku"]["loss"][k]
            out(f"| {pn} | {tide.STATE_NAMES[s]} | {k.sum()} | {act[k].mean():.1%} | " +
                " | ".join(f"{pred[n][k].mean():.1%}" for n in ("base", "T1", "T12", "ALL")) + " | " +
                " | ".join(f"{(S[n]['nirenpuku']['loss'][k] - b).mean():+.4f}" for n in ("T1", "T12", "ALL", "R")) + " |")


def venue_breakdown(df, R, S, venue, late):
    """R（全場）の後半：場・1着艇の進入コース・グレード別の2連複／3連単の対数損失の差。"""
    c = df["course"].to_numpy().reshape(-1, 6)
    rk = df["res_rank"].to_numpy().reshape(-1, 6)
    wc = np.where((rk == 1).any(1), c[np.arange(len(c)), np.argmax(rk == 1, 1)], 0)
    gr = df["grade"].astype(str).to_numpy().reshape(-1, 6)[:, 0]
    sb = S["base"]
    for n in ("R", "ALL"):
        out(f"\n## 案 {n}（後半）：区分ごとの対数損失の差（案−base）\n| 区分 | レース | 2連複 | 3連複 | 3連単 |\n|---|---|---|---|---|")
        for lab, key in (("1着の進入コース", wc), ("グレード", gr)):
            for v in np.unique(key[late]):
                k = late & (key == v) & sb["nirenpuku"]["has"] & sb["sanrentan"]["has"]
                if k.sum() < 100:
                    continue
                out(f"| {lab} {v} | {k.sum():,} | " + " | ".join(
                    f"{(S[n][bt]['loss'][k] - sb[bt]['loss'][k]).mean():+.4f}" for bt in E.LABELS) + " |")
        k = late & sb["nirenpuku"]["has"]
        dv = pd.DataFrame({"v": venue[k], "d2": S[n]["nirenpuku"]["loss"][k] - sb["nirenpuku"]["loss"][k],
                           "d3": S[n]["sanrentan"]["loss"][k] - sb["sanrentan"]["loss"][k]}).groupby("v").mean()
        out(f"\n場ごと（後半）：2連複で改善 {(dv['d2'] < 0).sum()}場・悪化 {(dv['d2'] > 0).sum()}場"
            f"（最も改善 {dv['d2'].idxmin()}場 {dv['d2'].min():+.4f}・最も悪化 {dv['d2'].idxmax()}場 {dv['d2'].max():+.4f}）。"
            f"3連単で改善 {(dv['d3'] < 0).sum()}場・悪化 {(dv['d3'] > 0).sum()}場。大村 2連複 {dv.loc[OMURA, 'd2']:+.4f}")


def importance(R):
    out("\n## 寄与（1着モデルの gain の割合）")
    for n in ("T1", "T2", "T12", "R", "ALL"):
        b = lgb.Booster(model_str=R[n]["win_model"])
        imp = pd.Series(b.feature_importance("gain"), index=b.feature_name())
        imp = imp / imp.sum()
        new = imp[[c for c in X.NEW if c in imp.index]].sort_values(ascending=False)
        rank = imp.rank(ascending=False)
        out(f"- {n}：新しい特徴量の合計 {new.sum():.2%}。上位 " + ", ".join(
            f"{k} {v:.2%}（全体{int(rank[k])}位）" for k, v in new.head(6).items()))


if __name__ == "__main__":
    main()
