"""実験（2026-12-15）：大村の潮位。その4：潮の状態ごとに、大村の1コース艇の1着確率を後からずらす補正（P案）。

モデルに潮の特徴量を入れても、大村は全体の4%しかないため木がほとんど使わなかった（寄与 0.1%未満）。
そこで base（win 方式）の1着確率に、大村の1コース艇だけ logit のずらしを足し、2連複は win 方式で作り直してから
補正 C1b（b 乗）を掛ける。3連単・3連複はずらした1着確率から作る。
  P0  潮を問わず1つのずらし（対照：潮を使わなくても同じだけ良くなるなら、潮の効果ではない）
  P4  潮の状態（満潮付近・干潮付近・上げ潮・下げ潮）ごとに4つのずらし
  P1  満潮付近だけ1つのずらし（学習期間の分析で満潮付近の1コース1着が高かったことから立てた仮説）
ずらしの値の決め方は2通り：
  …e  検証の前半（〜2026-05-06）の大村で決める
  …i  学習期間の最後の半年（2025-06-09〜2025-12-07）の大村で、その半年を除いて学習した内側モデルの予測で決める
       （本番の学び直しで補正を決めるのと同じ形）
評価は後半の大村（日単位ブートストラップ）。安定性は、前半を前後に分けて決め直した値を並べる。
実行: .venv/Scripts/python.exe scripts/experiment_tide_post.py   出力: models/experiments/omura_tide/post.md
"""
import pickle
import sqlite3
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from boatrace import adjust, combos, config, tide  # noqa: E402
import experiment_omura as EO  # noqa: E402
import experiment_omura_eval as E  # noqa: E402
import experiment_tide as X  # noqa: E402
from train_model import payouts  # noqa: E402

L = []


def out(m=""):
    L.append(m)
    print(m, flush=True)


def shifted(pw, m1, st, shifts):
    """shifts＝{状態: ずらし}（"all" なら全状態に共通）。大村の1コース艇の logit に足して合計1に戻す。"""
    s = np.zeros_like(pw)
    for k, v in shifts.items():
        rows = np.ones(len(st), bool) if k == "all" else (st == k)
        s += m1 * rows[:, None] * v
    return adjust.shift_win(pw, s)


def fit_shifts(pw, m1, st, ywin, per_state):
    """per_state：True＝4状態それぞれ、False＝共通1つ、"high"＝満潮付近だけ。"""
    ok = ywin >= 0
    keys = list(range(4)) if per_state is True else ([0] if per_state == "high" else ["all"])
    res = {}
    for k in keys:
        rows = ok & (np.ones(len(st), bool) if k == "all" else (st == k))
        res[k] = adjust._golden(lambda v: adjust.nll(shifted(pw[rows], m1[rows], st[rows], {k: v}), ywin[rows]), -2, 2)
    return res


def bet_probs(pw, b, gamma):
    pair = adjust.power(combos.pair_from_win(pw), b)
    tri = combos.trifecta_from_win(pw, *gamma)
    return {"nirenpuku": pair, "sanrenpuku": combos.trio_from_trifecta(tri), "sanrentan": tri}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    with open(X.OUT / "res_base.pkl", "rb") as f:
        base = pickle.load(f)
    full = X.load_all()
    b, gamma, TH = base["adjust"]["c1"]["b"], base["gamma"], base["threshold"]
    va = full[full["race_date"] >= EO.V_START.isoformat()].reset_index(drop=True)
    om_rows = (va["venue_code"].astype(int) == EO.OMURA).to_numpy().reshape(-1, 6)[:, 0]
    df = va[np.repeat(om_rows, 6)].reset_index(drop=True)
    pw = base["pw"][om_rows]
    rid = df["race_id"].to_numpy().reshape(-1, 6)[:, 0]
    date_ = df["race_date"].to_numpy().reshape(-1, 6)[:, 0]
    st = df["tide_state"].to_numpy().reshape(-1, 6)[:, 0]
    m1 = adjust.course1_mask(df).astype(float)
    y = adjust.outcomes(df)
    early, late = date_ <= E.FIT_END, date_ >= E.EVAL_START
    e_days = np.unique(date_[early])
    split = e_days[len(e_days) // 2]

    # 学習期間の最後の半年（内側モデルの予測）
    inner = full[(full["race_date"] >= EO.INNER_START.isoformat()) & (full["race_date"] <= EO.A_END.isoformat())]
    inner = inner[inner["venue_code"].astype(int) == EO.OMURA].reset_index(drop=True)
    with open(EO.OUT / "res_base.pkl", "rb") as f:
        mwi = lgb.Booster(model_str=pickle.load(f)["base_models"]["win_i"])
    pw_i = mwi.predict(inner[X.BASE]).reshape(-1, 6)
    st_i = inner["tide_state"].to_numpy().reshape(-1, 6)[:, 0]
    m1_i = adjust.course1_mask(inner).astype(float)
    y_i = adjust.outcomes(inner)

    vals = {
        "P0e": fit_shifts(pw[early], m1[early], st[early], y["win"][early], False),
        "P4e": fit_shifts(pw[early], m1[early], st[early], y["win"][early], True),
        "P1e": fit_shifts(pw[early], m1[early], st[early], y["win"][early], "high"),
        "P0i": fit_shifts(pw_i, m1_i, st_i, y_i["win"], False),
        "P1i": fit_shifts(pw_i, m1_i, st_i, y_i["win"], "high"),
        "P4i": fit_shifts(pw_i, m1_i, st_i, y_i["win"], True),
    }
    stab = {part: fit_shifts(pw[sel], m1[sel], st[sel], y["win"][sel], True)
            for part, sel in (("前半の前", early & (date_ < split)), ("前半の後", early & (date_ >= split)),
                              ("後半（参考・評価には使わない）", late))}
    fmt = lambda d: "、".join(f"{tide.STATE_NAMES.get(k, '共通')} {v:+.3f}" for k, v in d.items())  # noqa: E731
    out(f"# 潮の状態ごとの、大村の1コース艇の1着確率のずらし（logit。+＝強める）\n\nbase：win 方式・b={b}・γ={gamma}\n")
    out("## 値\n| 案 | 決めた期間 | ずらし |\n|---|---|---|")
    for n, v in vals.items():
        out(f"| {n} | {'検証の前半' if n.endswith('e') else '学習期間の最後の半年'} | {fmt(v)} |")
    out("\n## 安定性（P4 を期間を分けて決め直した値）\n| 期間 | ずらし |\n|---|---|")
    for part, v in stab.items():
        out(f"| {part} | {fmt(v)} |")

    pays = {bt: payouts(con, EO.V_START.isoformat(), EO.T.isoformat(), nm) for bt, (nm, _) in combos.BET_TYPES.items()}
    mask = {bt: np.array([[lab in pays[bt].get(r, {}) for lab in E.LABELS[bt]] for r in rid]) for bt in E.LABELS}
    sb = E.score(bet_probs(pw, b, gamma), mask)
    rng = np.random.default_rng(3)
    out("\n## 後半・大村（差は案−base、95%区間は日単位ブートストラップ。しきい値は base と同じ）\n"
        "| 案 | 券種 | 対数損失 | 差 | 95%区間 | 1位の的中 | 差 | 推奨数 | 推奨の的中 |\n|---|---|---|---|---|---|---|---|---|")
    for n in ["base"] + list(vals):
        s = sb if n == "base" else E.score(bet_probs(shifted(pw, m1, st, vals[n]), b, gamma), mask)
        x = E.summ(s, TH, late)
        for bt in E.LABELS:
            k = late & s[bt]["has"]
            dl = s[bt]["loss"][k] - sb[bt]["loss"][k]
            cl = E.boot(date_[k], dl, rng)
            out(f"| {n} | {E.NAMES[bt]} | {x[bt]['loss']:.4f} | {dl.mean():+.4f} | [{cl[0]:+.4f}, {cl[1]:+.4f}] | "
                f"{x[bt]['top1']:.1%} | {(s[bt]['hit'][k].astype(float) - sb[bt]['hit'][k]).mean():+.1%} | "
                f"{x[bt]['rec']} | {x[bt]['rec_hit']:.1%} |")
    # P4 と P0 の差（潮の分だけの上乗せ）
    out("\n## 潮の分だけの上乗せ（P4・P1 − P0、後半・大村）\n| 決め方 | 券種 | 差 | 95%区間 |\n|---|---|---|---|")
    for suf in ("e", "i"):
        s0 = E.score(bet_probs(shifted(pw, m1, st, vals["P0" + suf]), b, gamma), mask)
        for pn in ("P4", "P1"):
            s4 = E.score(bet_probs(shifted(pw, m1, st, vals[pn + suf]), b, gamma), mask)
            for bt in E.LABELS:
                k = late & s4[bt]["has"]
                dl = s4[bt]["loss"][k] - s0[bt]["loss"][k]
                cl = E.boot(date_[k], dl, rng)
                out(f"| {pn}{suf}−P0{suf} | {E.NAMES[bt]} | {dl.mean():+.4f} | [{cl[0]:+.4f}, {cl[1]:+.4f}] |")
    (X.OUT / "post.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
