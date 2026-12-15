"""実験（2026-12-15）：大村の潮位。その1：データで潮の効果があるかを見る＋佐世保からのずれ（lag）を選ぶ。

- lag（0〜3時間、0.5刻み）は学習期間（〜2025-12-07）の大村のレースだけで選ぶ（検証期間の答えは見ない）。
  基準：「1コース（本番の進入）が1着か」を潮の状態（4区分）で分けたときの対数尤度の伸び（定数との差）。
- 傾向は、学習期間と検証1年に分けて示す（同じ向きが続くかを見る）。区間は 2×標準誤差。
この集計は「過去のレースの説明」なので、本番の進入（res_course）・決まり手を使ってよい（特徴量には使わない）。
実行: .venv/Scripts/python.exe scripts/experiment_tide_analyze.py   出力: models/experiments/omura_tide/analyze.md, lag.json
"""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from boatrace import config, tide  # noqa: E402

OMURA = 24
TRAIN_END, V_START, T = "2025-12-07", "2025-12-08", "2026-12-07"
OUT = config.MODEL_DIR / "experiments" / "omura_tide"
LAGS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
L = []


def out(m=""):
    L.append(m)
    print(m, flush=True)


def load_races(con):
    r = pd.read_sql_query(
        "SELECT r.race_id, r.race_date, r.race_no, r.deadline_time, r.res_technique, r.grade, "
        "MAX(CASE WHEN e.res_rank=1 THEN e.res_course END) AS win_course, "
        "MAX(CASE WHEN e.res_rank=2 THEN e.res_course END) AS second_course "
        "FROM races r JOIN entries e USING(race_id) WHERE r.venue_code=? AND r.res_status='成立' AND r.race_date<=? "
        "GROUP BY r.race_id", con, params=(OMURA, T))
    r["dt"] = tide.deadline_times(r["race_date"], r["deadline_time"])
    return r.dropna(subset=["win_course", "dt"]).reset_index(drop=True)


def ll_gain(y, g):
    """2値 y を区分 g で分けたときの対数尤度 − 定数の対数尤度。"""
    def ll(p, n1, n):
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return n1 * np.log(p) + (n - n1) * np.log(1 - p)
    tot = ll(y.mean(), y.sum(), len(y))
    s = pd.DataFrame({"y": y, "g": g}).groupby("g")["y"].agg(["sum", "count"])
    return float(sum(ll(a / b, a, b) for a, b in s.to_numpy()) - tot)


def rate_table(d, key, label, names=None):
    out(f"\n| {label} | 期間 | レース | 1コース1着 | ±2SE | 1コース2着以内 | 逃げ以外の決まり手（差し／まくり／まくり差し／抜き・恵まれ） |\n|---|---|---|---|---|---|---|")
    for v in sorted(d[key].dropna().unique()):
        for pn, pm in (("学習期間", d["race_date"] <= TRAIN_END), ("検証1年", d["race_date"] >= V_START)):
            g = d[(d[key] == v) & pm]
            if len(g) < 30:
                continue
            p = (g["win_course"] == 1).mean()
            p2 = ((g["win_course"] == 1) | (g["second_course"] == 1)).mean()
            tech = g["res_technique"].fillna("")
            km = [(tech == "差し").mean(), (tech == "まくり").mean(), (tech == "まくり差し").mean(),
                  tech.isin(["抜き", "恵まれ"]).mean()]
            nm = names.get(int(v), v) if names else v
            out(f"| {nm} | {pn} | {len(g)} | {p:.1%} | ±{2 * np.sqrt(p * (1 - p) / len(g)):.1%} | {p2:.1%} | "
                + "／".join(f"{x:.1%}" for x in km) + " |")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    r = load_races(con)
    hs, ev = tide.load()
    tr = r["race_date"] <= TRAIN_END
    y1 = (r["win_course"] == 1).astype(int).to_numpy()
    out(f"# 大村の潮位（佐世保 QD の推算潮位）とレースの傾向\n\n大村の成立レース {len(r):,}（学習期間 〜{TRAIN_END}：{tr.sum():,}、"
        f"検証1年 {V_START}〜{T}：{(~tr).sum():,}）。締切予定時刻 {r['deadline_time'].min()}〜{r['deadline_time'].max()}\n")

    out("## lag（佐世保からの遅れ）の選択：学習期間の大村で、1コース1着を潮の状態（4区分）で分けたときの対数尤度の伸び\n"
        "| lag（時間） | 学習期間の伸び | （参考）検証1年の伸び | 状態の内訳（学習期間：満潮付近／干潮付近／上げ／下げ） |\n|---|---|---|---|")
    gains = {}
    for lag in LAGS:
        st = tide.at_times(r["dt"], hs, ev, lag)["tide_state"].to_numpy()
        gains[lag] = ll_gain(y1[tr], st[tr])
        gv = ll_gain(y1[~tr], st[~tr])
        share = pd.Series(st[tr]).value_counts(normalize=True).reindex([0, 1, 2, 3]).fillna(0)
        out(f"| {lag} | {gains[lag]:.2f} | {gv:.2f} | " + "／".join(f"{x:.0%}" for x in share) + " |")
    lag = max(gains, key=gains.get)
    out(f"\n選んだ lag = {lag} 時間（学習期間で伸びが最大）。目安：区分が4つなので、効果が無くても伸びは平均 1.5 ほど出る"
        "（自由度3のカイ二乗の半分）。伸びが 3.9 を超えると「5%水準で偶然とは言いにくい」。\n")
    (OUT / "lag.json").write_text(json.dumps({"lag_h": lag, "gains_train": gains}, ensure_ascii=False, indent=1), encoding="utf-8")

    f = tide.at_times(r["dt"], hs, ev, lag)
    r = pd.concat([r, f], axis=1)
    out(f"## 潮の状態別（lag={lag}）")
    rate_table(r, "tide_state", "潮の状態", tide.STATE_NAMES)
    r["level_bin"] = pd.qcut(r["tide_level"], 3, labels=["低い", "中くらい", "高い"])
    out("\n## 締切時刻の潮位（3等分）")
    rate_table(r, "level_bin", "潮位")
    r["range_bin"] = pd.qcut(r["tide_range_day"], 3, labels=["小さい（小潮寄り）", "中くらい", "大きい（大潮寄り）"])
    out("\n## その日の干満差（3等分）")
    rate_table(r, "range_bin", "干満差")
    r["rate_bin"] = pd.cut(r["tide_rate"], [-999, -30, -10, 10, 30, 999],
                           labels=["強い下げ（<-30cm/時）", "下げ", "ほぼ止まり（±10）", "上げ", "強い上げ（>30）"])
    out("\n## 1時間あたりの変化")
    rate_table(r, "rate_bin", "潮の動き")
    # 全体の検定（学習期間・検証1年それぞれ）
    for pn, pm in (("学習期間", tr.to_numpy()), ("検証1年", ~tr.to_numpy())):
        out(f"\n{pn}：1コース1着の対数尤度の伸び 状態={ll_gain(y1[pm], r['tide_state'].to_numpy()[pm]):.2f}（自由度3）・"
            f"潮位3等分={ll_gain(y1[pm], r['level_bin'].astype(str).to_numpy()[pm]):.2f}（2）・"
            f"干満差3等分={ll_gain(y1[pm], r['range_bin'].astype(str).to_numpy()[pm]):.2f}（2）・"
            f"動き5区分={ll_gain(y1[pm], r['rate_bin'].astype(str).to_numpy()[pm]):.2f}（4）")
    out("\n（目安：自由度2なら 3.0、3なら 3.9、4なら 4.7 を超えると5%水準で偶然とは言いにくい）")
    (OUT / "analyze.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
