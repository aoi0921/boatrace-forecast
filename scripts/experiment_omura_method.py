"""実験（2026-12-15）：大村。その4：2連複の作り方（top2 方式／win 方式）を、補正 b を掛けた後で比べる（D0）。
base（retrain.py の A と同じ手順）は方式を補正の前に選ぶため top2 になったが、本番モデル（meta.json）は win。
方式と b は前半（〜2026-05-06）の全場で決め、後半で評価する。出力：models/experiments/omura/method.md"""
import pickle
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from boatrace import adjust, combos, config  # noqa: E402
import experiment_omura_eval as E  # noqa: E402
import experiment_omura_extra as X  # noqa: E402
from experiment_omura import FEAT_PKL, OMURA, OUT, T, V_START  # noqa: E402
from train_model import payouts  # noqa: E402

L = []


def out(m=""):
    L.append(m)
    print(m, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    base = pickle.load(open(OUT / "res_base.pkl", "rb"))
    full = pd.read_pickle(FEAT_PKL)
    df = full[full["race_date"] >= V_START.isoformat()][E.COLS].reset_index(drop=True)
    rid = df["race_id"].to_numpy().reshape(-1, 6)[:, 0]
    date_ = df["race_date"].to_numpy().reshape(-1, 6)[:, 0]
    venue = df["venue_code"].to_numpy().reshape(-1, 6)[:, 0].astype(int)
    om, early, late = venue == OMURA, date_ <= E.FIT_END, date_ >= E.EVAL_START
    pays = {bt: payouts(con, V_START.isoformat(), T.isoformat(), nm) for bt, (nm, _) in combos.BET_TYPES.items()}
    mask = {bt: np.array([[lab in pays[bt].get(r, {}) for lab in E.LABELS[bt]] for r in rid]) for bt in E.LABELS}
    y = adjust.outcomes(df)
    raws = {"top2": combos.pair_from_top2(base["q"]), "win": combos.pair_from_win(base["pw"])}
    fit = {}
    for m, raw in raws.items():
        ll = {float(b): adjust.nll(adjust.power(raw[early], b), y["pair"][early]) for b in E.GRID}
        b = min(ll, key=ll.get)
        fit[m] = (b, ll[b])
    sel = min(fit, key=lambda m: fit[m][1])
    out(f"# 2連複の作り方（D0）\n\n前半の全場で b を決めた後の対数損失：top2 b={fit['top2'][0]} → {fit['top2'][1]:.4f}／"
        f"win b={fit['win'][0]} → {fit['win'][1]:.4f}。前半で選ばれる方式＝{sel}\n")
    allr = np.ones(len(rid), bool)
    sb = E.score(E.probs(base, df, allr), mask)
    r0 = dict(base, method="win")
    s0 = E.score(E.probs(r0, df, allr, adj={"c1": {"a": 1.0, "b": fit["win"][0]}}), mask)
    # 推奨しきい値（2連複）：前半の全場で推奨が15%になる値（本番と同じ決め方を前半に当てたもの）
    th0 = dict(base["threshold"], nirenpuku=round(float(np.quantile(s0["nirenpuku"]["maxp"][early & s0["nirenpuku"]["has"]], 0.85)), 3))
    thb = dict(base["threshold"], nirenpuku=round(float(np.quantile(sb["nirenpuku"]["maxp"][early & sb["nirenpuku"]["has"]], 0.85)), 3))
    rng = np.random.default_rng(2)
    out("## 後半の2連複（D0＝win 方式＋前半で決めた b。3連複・3連単は1着確率から作るので変わらない）\n"
        "| 範囲 | 案 | 対数損失 | 差 | 95%区間 | 1位の的中 | 差の95%区間 | 正解の平均順位 | しきい値 | 推奨数 | 推奨の割合 | 推奨の的中 |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for lab, m in (("大村", om & late), ("大村以外", ~om & late), ("全場", late)):
        for n, s, th in (("base（top2）", sb, thb), ("D0（win）", s0, th0)):
            x = E.summ(s, th, m)["nirenpuku"]
            k = m & s["nirenpuku"]["has"]
            dl = s["nirenpuku"]["loss"][k] - sb["nirenpuku"]["loss"][k]
            dh = s["nirenpuku"]["hit"][k].astype(float) - sb["nirenpuku"]["hit"][k]
            cl, ch = E.boot(date_[k], dl, rng), E.boot(date_[k], dh, rng)
            out(f"| {lab} | {n} | {x['loss']:.4f} | {dl.mean():+.4f} | [{cl[0]:+.4f}, {cl[1]:+.4f}] | {x['top1']:.1%} | "
                f"[{ch[0]:+.1%}, {ch[1]:+.1%}] | {x['rank']:.2f} | {th['nirenpuku']} | {x['rec']} | {x['share']:.1%} | {x['rec_hit']:.1%} |")
    for lab, m in (("大村", om), ("全場", allr)):
        p, a, _ = X.top2_gap(df[np.repeat(m, 6)], s0_pair := E.probs(r0, df, m, adj={"c1": {"a": 1.0, "b": fit["win"][0]}})["nirenpuku"])
        out(f"\nD0 の1コース艇の2着以内（検証1年・{lab}）：予測 {p:.1%}・実際 {a:.1%}・差 {a - p:+.1%}")
    # 前半を前後に分けて方式と b を決め直す（安定性）
    e_days = np.unique(date_[early])
    split = e_days[len(e_days) // 2]
    out(f"\n安定性（前半を {split} の前後に分けて決め直し）：")
    for part, pm in (("前", early & (date_ < split)), ("後", early & (date_ >= split))):
        r = {}
        for m, raw in raws.items():
            ll = {float(b): adjust.nll(adjust.power(raw[pm], b), y["pair"][pm]) for b in E.GRID}
            b = min(ll, key=ll.get)
            r[m] = (b, round(ll[b], 4))
        out(f"- {part}の部分：top2 b={r['top2'][0]} 損失 {r['top2'][1]}／win b={r['win'][0]} 損失 {r['win'][1]} → {min(r, key=lambda k: r[k][1])}")
    (OUT / "method.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
