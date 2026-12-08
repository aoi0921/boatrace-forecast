"""今の本番モデルに、確率の補正（予想AI 段階3：C1b＝2連複の確率の鋭さ）を入れる（1回だけの作業。2026-12-09 ユーザー決定）。

- 補正の値 b は、実験（scripts/experiment_adjust.py）で検証期間の前半（2025-11-07〜2026-05-06）だけから決めた 1.38。
- 2連複の推奨のしきい値は、補正後の確率で、同じ前半で推奨が約15%になる値に決め直す（今までと同じ決め方）。
- 過去1年の成績（meta の valid・recommended_valid）は、補正後の確率で検証期間全体について計算し直す。
- 3連複・3連単は補正で変わらないので、そのまま。
- 書き換える前の meta.json・ana_valid.json・rank_calib.json は models/archive/<学習の終わり>_before_adjust/ に残す。
  この後 scripts/eval_ana.py を実行して、穴の検証と予測順位の実績を補正後の確率で作り直す。

実行: .venv/Scripts/python.exe scripts/apply_adjust_current.py
"""
import json
import shutil
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from boatrace import config, features, predict  # noqa: E402
from train_model import evaluate, keep_full_races, payouts, pick_threshold_by_share, recommend_stats, to_matrix  # noqa: E402

PARAMS = {"c1": {"a": 1.0, "b": 1.38}}
FIT_END = "2026-05-06"  # 補正の値としきい値を決めた期間の終わり（検証期間の前半）
SHARE = 0.15


def main() -> int:
    meta, boosters = predict.load_models()
    if meta.get("adjust"):
        print("すでに補正が入っています:", meta["adjust"])
        return 1
    con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    v0, v1 = meta["valid_range"]
    df = keep_full_races(features.build(con, v0, v1))
    ids = to_matrix(df, "race_id")[:, 0]
    adj_meta = dict(meta, adjust=PARAMS)
    pair = predict.race_probs(adj_meta, boosters, df[meta.get("features", features.FEATURES)], df)["nirenpuku"]
    pays = payouts(con, v0, v1, "2連複")
    ev_all = evaluate(ids, pair, pays, list(_labels()))
    first = df.groupby("race_id", sort=True)["race_date"].first().reindex(ids).to_numpy() <= FIT_END
    ev_first = evaluate(ids[first], pair[first], pays, list(_labels()))
    th = pick_threshold_by_share(ev_first["_maxp"], SHARE)
    rec = recommend_stats(ev_all, th)

    archive = config.MODEL_DIR / "archive" / f"{meta['train_range'][1]}_before_adjust"
    archive.mkdir(parents=True, exist_ok=True)
    for f in ("meta.json", "ana_valid.json", "rank_calib.json"):
        if (config.MODEL_DIR / f).exists():
            shutil.copy2(config.MODEL_DIR / f, archive / f)
    old = meta["bet_types"]["nirenpuku"]
    meta["adjust"] = PARAMS
    meta["adjust_note"] = "2026-12-09 段階3：2連複の確率の鋭さ（b は検証期間の前半で決定。docs/experiments.md）"
    meta["bet_types"]["nirenpuku"] = dict(old, threshold=th,
                                          valid={k: v for k, v in ev_all.items() if not k.startswith("_")},
                                          recommended_valid=rec)
    (config.MODEL_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"補正を入れました: {PARAMS}（旧ファイルは {archive}）")
    print(f"2連複 しきい値 {old['threshold']} → {th}")
    print(f"2連複 対数損失 {old['valid']['logloss']:.4f} → {ev_all['logloss']:.4f} ／ 1位の的中 {ev_all['top1']:.1%}")
    print(f"推奨 {old['recommended_valid']} → {rec}")
    return 0


def _labels():
    from boatrace import combos
    return combos.BET_TYPES["nirenpuku"][1]


if __name__ == "__main__":
    sys.exit(main())
