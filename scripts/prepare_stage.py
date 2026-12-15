"""段階型（方式 "stage"）を本番に入れる準備（2026-12-15 ユーザー指示「準備を進める」）。本番は差し替えない。

毎月の学び直し（retrain.py）と同じ手順で、次の2つを同じデータ・同じ期間で作って比べる。
  今の作り方  ：2連複の作り方の候補を ("win", "top2") に絞った build_settings（今の本番の手順）
  新しい作り方：候補に "stage" を足した build_settings（retrain.PAIR_METHODS。次回からの学び直しと同じ）
検証A：直近1年を除いた過去2年で学習し、直近1年で1回だけ評価する。本数・γ・補正 b・推奨しきい値は学習期間の最後の半年で決める。
本番の候補：新しい作り方で最新の日までの2年で学習し直し、models/candidate/ に置く（retrain.write_candidate）。
  元の models/candidate/ は models/experiments/race_model/candidate_before_stage/ に写してから書き換える。
報告：models/candidate/report_stage.md と data/logs/prepare_stage_YYYYMMDD.md

実行: .venv/Scripts/python.exe scripts/prepare_stage.py
"""
import shutil
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from boatrace import combos, config, features  # noqa: E402
import retrain as R  # noqa: E402
from experiment_omura_eval import boot  # noqa: E402
from train_model import all_probs, keep_full_races, to_matrix  # noqa: E402

NAMES = {"nirenpuku": "2連複", "sanrenpuku": "3連複", "sanrentan": "3連単"}
BANDS = {"nirenpuku": [0, .01, .02, .05, .1, .2, .3, 1.01], "sanrenpuku": [0, .005, .01, .02, .05, .1, .2, 1.01],
         "sanrentan": [0, .001, .002, .005, .01, .02, .05, 1.01]}
L = []


def out(m=""):
    L.append(m)
    print(m, flush=True)


def per_race(con, test, S, v_start, T):
    """券種ごとの確率・正解の印（払戻のある組）・レースごとの対数損失。"""
    probs = all_probs(test, S["win"], S["top2"], S["method"], *S["gamma"], adjust_params=S["adjust"], stage_models=S)
    ids = to_matrix(test, "race_id")[:, 0]
    res = {}
    for bt, (nm, labs) in combos.BET_TYPES.items():
        pays = R.payouts(con, v_start.isoformat(), T.isoformat(), nm)
        m = np.array([[lab in pays.get(r, {}) for lab in labs] for r in ids])
        res[bt] = {"p": probs[bt], "m": m, "loss": -np.log(np.clip((probs[bt] * m).sum(1), 1e-9, None)),
                   "hit": m[np.arange(len(m)), probs[bt].argmax(1)], "has": m.any(1)}
    return res


def nofav_ratio(r, bt):
    """本命（1着確率が最も高い艇）を含まない組の、確率の帯ごとの 実際÷予測 と全体の比。"""
    tri = r["sanrentan"]["p"]
    win_p = np.zeros((len(tri), 6))
    for k, (i, _, _) in enumerate(combos.PERMS):
        win_p[:, i] += tri[:, k]
    fav = win_p.argmax(1)
    labs = combos.BET_TYPES[bt][1]
    has_fav = np.array([[str(f + 1) in lab.split("-") for lab in labs] for f in range(6)])[fav]
    sel = ~has_fav & r[bt]["has"][:, None]
    p, h = r[bt]["p"][sel], r[bt]["m"][sel]
    e = BANDS[bt]
    b = np.clip(np.digitize(p, e) - 1, 0, len(e) - 2)
    cells = []
    for i in range(len(e) - 1):
        k = b == i
        cells.append(f"{h[k].sum() / p[k].sum():.2f}" if k.sum() > 50 else "-")
    return cells, h.sum() / p.sum()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    T = R.last_complete_day(con)
    v_start = T - timedelta(days=R.VALID_DAYS - 1)
    a_end = v_start - timedelta(days=1)
    a_start = a_end - timedelta(days=R.TRAIN_DAYS - 1)
    b_start = T - timedelta(days=R.TRAIN_DAYS - 1)
    print(f"[{datetime.now():%H:%M}] T={T} 検証 {v_start}〜{T}。特徴量を作成中…", flush=True)
    df = keep_full_races(features.build(con, a_start.isoformat(), T.isoformat()))
    test = df[df["race_date"] >= v_start.isoformat()]

    print(f"[{datetime.now():%H:%M}] A（今の作り方：win/top2）", flush=True)
    A_old = R.build_settings(con, df, a_start, a_end, methods=("win", "top2"))
    print(f"[{datetime.now():%H:%M}] A（新しい作り方：stage を含む）", flush=True)
    A_new = R.build_settings(con, df, a_start, a_end)
    s_old = R.score(con, test, A_old, A_old["method"], A_old["gamma"], A_old["threshold"], v_start, T,
                    adjust_params=A_old["adjust"])
    s_new = R.score(con, test, A_new, A_new["method"], A_new["gamma"], A_new["threshold"], v_start, T,
                    adjust_params=A_new["adjust"])
    r_old, r_new = per_race(con, test, A_old, v_start, T), per_race(con, test, A_new, v_start, T)
    days = to_matrix(test, "race_date")[:, 0]

    print(f"[{datetime.now():%H:%M}] B（本番の候補：最新の日までの2年）", flush=True)
    B = R.build_settings(con, df, b_start, T)
    cand = R.CANDIDATE_DIR
    backup = config.MODEL_DIR / "experiments" / "race_model" / "candidate_before_stage"
    if cand.exists() and not backup.exists():
        shutil.copytree(cand, backup)
    R.write_candidate(A_new, B, s_new, v_start, T)

    rng = np.random.default_rng(0)
    out(f"# 段階型（stage）を本番に入れる準備：検証Aの比較（{datetime.now():%Y-%m-%d %H:%M}）\n")
    out(f"- 最新の日 T={T}。検証 {v_start}〜{T}（直近1年）。検証用モデルの学習 {a_start}〜{a_end}。本数・γ・補正 b・推奨しきい値は"
        f"学習期間の最後の{R.INNER_DAYS}日で決めた（retrain.py と同じ手順）。")
    for nm, A in (("今の作り方", A_old), ("新しい作り方", A_new)):
        out(f"- {nm}：方式={A['method']}、本数={A['iterations']}、γ={A['gamma']}、補正={A['adjust']}、しきい値={A['threshold']}、"
            f"2連複の作り方の比較（補正前の対数損失）={ {k: round(v, 4) for k, v in A['pair_logloss_inner'].items()} }")
    out(f"- 本番の候補 B（models/candidate/）：学習 {B['train_range'][0]}〜{B['train_range'][1]}、方式={B['method']}、"
        f"本数={B['iterations']}、補正={B['adjust']}、しきい値={B['threshold']}")
    out("\n## 直近1年の成績（差は 新−今、95%区間は日単位ブートストラップ）\n| 券種 | 作り方 | 対数損失 | 差 [95%区間] | 1位の的中 | 差 [95%区間] | "
        "上位3組 | 上位10組 | 推奨の割合 | 推奨の的中 |\n|---|---|---|---|---|---|---|---|---|---|")
    for bt in combos.BET_TYPES:
        k = r_old[bt]["has"] & r_new[bt]["has"]
        dl = r_new[bt]["loss"][k] - r_old[bt]["loss"][k]
        dh = r_new[bt]["hit"][k].astype(float) - r_old[bt]["hit"][k]
        cl, ch = boot(days[k], dl, rng), boot(days[k], dh, rng)
        for nm, s, d in (("今", s_old, ""), ("新", s_new, f"{dl.mean():+.4f} [{cl[0]:+.4f}, {cl[1]:+.4f}]")):
            e, rc = s["ev"][bt], s["rec"][bt]
            d2 = "" if nm == "今" else f"{dh.mean():+.2%} [{ch[0]:+.2%}, {ch[1]:+.2%}]"
            out(f"| {NAMES[bt]} | {nm} | {e['logloss']:.4f} | {d} | {e['top1']:.2%} | {d2} | {e['top3']:.1%} | {e['top10']:.1%} | "
                f"{rc['share']:.1%} | {rc['hit_rate']:.1%} |")
    out("\n## 穴の当てはまり（直近1年、本命を含まない組の 実際÷予測。1に近いほど正しい）")
    for bt in combos.BET_TYPES:
        e = BANDS[bt]
        out(f"\n### {NAMES[bt]}\n| 作り方 | " + " | ".join(f"{e[i]:.3g}〜{e[i + 1]:.3g}" for i in range(len(e) - 1)) +
            " | 全体 |\n|---|" + "---|" * len(e))
        for nm, r in (("今", r_old), ("新", r_new)):
            cells, tot = nofav_ratio(r, bt)
            out(f"| {nm} | " + " | ".join(cells) + f" | {tot:.3f} |")
    out("\n## 穴の候補（本命を外した上位3組）の的中（直近1年、retrain.ana_stats と同じ定義）\n| 券種 | 作り方 | 全レース | 荒れそうなレース |\n|---|---|---|---|")
    for bt in combos.BET_TYPES:
        for nm, s in (("今", s_old), ("新", s_new)):
            a = s["ana"]["bet_types"][bt]
            out(f"| {NAMES[bt]} | {nm} | {a['all']['ana_hit']:.1%} | {a['rough']['ana_hit']:.1%}（{a['rough']['races']:,}レース） |")
    out(f"\n荒れそう（本命の2着以内確率<{R.ROUGH_LINE:.0%}）の割合（直近1年）：今 {s_old['ana']['rough_share']:.1%}・新 {s_new['ana']['rough_share']:.1%}")
    out("\n## 推奨しきい値と「荒れそう」の案（設定の半年＝学習期間の最後の182日で求めた値）")
    out("| モデル | 推奨しきい値 2連複／3連複／3連単（推奨約15%） | 今の55%での荒れそうの割合 | 荒れそうが6.4%になる線 |\n|---|---|---|---|")
    for nm, S in (("検証用A（新）", A_new), ("検証用A（今）", A_old), ("本番の候補 B（新）", B)):
        th, ro = S["threshold"], S["rough"]
        out(f"| {nm} | {th['nirenpuku']}／{th['sanrenpuku']}／{th['sanrentan']} | {ro['share_at_current']:.1%} | {ro['line_for_share']:.3f} |")
    text = "\n".join(L) + "\n"
    (cand / "report_stage.md").write_text(text, encoding="utf-8")
    (config.DATA_DIR / "logs").mkdir(parents=True, exist_ok=True)
    (config.DATA_DIR / "logs" / f"prepare_stage_{datetime.now():%Y%m%d}.md").write_text(text, encoding="utf-8")
    print(f"[{datetime.now():%H:%M}] 保存 {cand}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
