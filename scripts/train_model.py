"""フェーズ3: LightGBM で各艇の確率を学習し、券種ごとの組み合わせ確率に変換して直近1年で検証する。

券種: 2連複（15通り）・3連複（20通り）・3連単（120通り）

時系列の分け方（ランダム分割はしない）:
  内側学習   FULL_START 〜 INNER_END       … 木の本数・変換方式・γ・推奨しきい値を決めるための学習
  内側検証   INNER_START 〜 TRAIN_END      … 上を決める（検証期間の答えは見ない）
  本番学習   FULL_START 〜 TRAIN_END       … 決めた設定で学習し直す
  検証       VALID_START 〜 FULL_END       … 最後に1回だけ評価する（直近1年）

実行: uv run python scripts/train_model.py
"""
import itertools
import json
import sqlite3
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boatrace import adjust, combos, config, features, stage  # noqa: E402

INNER_END, INNER_START = "2025-05-06", "2025-05-07"
TARGET_HIT = 0.45           # 2連複の推奨レースの狙い（合格ライン40〜50%の中央）
MIN_RECOMMEND_SHARE = 0.03  # 推奨が少なすぎると当てにならないので、最低でも全レースの3%は推奨する
GAMMA_GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]  # 3連単の2着・3着の調整（1.0＝ハービル法そのまま）
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=42)
MODEL_DIR = config.MODEL_DIR
BASELINE = {"nirenpuku": "1-2", "sanrenpuku": "1-2-3", "sanrentan": "1-2-3"}  # 「毎回これを選ぶ」比較用


def to_matrix(df: pd.DataFrame, col: str) -> np.ndarray:
    """1行＝1艇の列を (レース数, 6) の行列にする（艇番順）。"""
    return df[col].to_numpy().reshape(-1, 6)


def keep_full_races(df: pd.DataFrame) -> pd.DataFrame:
    ok = df.groupby("race_id")["boat_no"].transform(lambda s: len(s) == 6 and sorted(s) == [1, 2, 3, 4, 5, 6])
    return df[ok].sort_values(["race_date", "race_id", "boat_no"]).reset_index(drop=True)


def payouts(con, start: str, end: str, bet_type: str) -> dict:
    out: dict[str, dict[str, int]] = {}
    for rid, combo, amount in con.execute(
        "SELECT p.race_id, p.combo, p.amount FROM payouts p JOIN races r USING(race_id) "
        "WHERE p.bet_type=? AND r.race_date BETWEEN ? AND ?", (bet_type, start, end)):
        out.setdefault(rid, {})[combo] = amount
    return out


def fit(train: pd.DataFrame, target: str, valid: pd.DataFrame | None = None, rounds: int = 3000):
    dtr = lgb.Dataset(train[features.FEATURES], train[target], categorical_feature=features.CATEGORICAL)
    if valid is None:
        return lgb.train(PARAMS, dtr, num_boost_round=rounds)
    dva = lgb.Dataset(valid[features.FEATURES], valid[target], reference=dtr)
    return lgb.train(PARAMS, dtr, num_boost_round=rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def all_probs(df: pd.DataFrame, m_win, m_top2, pair_method: str, g2: float, g3: float,
              feats: list[str] | None = None, adjust_params: dict | None = None, stage_models: dict | None = None) -> dict:
    """券種 → (レース数, 組み合わせ数) の確率。feats＝モデルが学習した特徴量の一覧（省略時は今の一覧）。
    adjust_params＝確率の後からの補正（src/boatrace/adjust.py。predict.race_probs と同じ掛け方）。
    pair_method="stage"（段階型。src/boatrace/stage.py）のときは stage_models={"stage2","stage3"} を渡す。
    このとき3連単は段階型で作り（γは使わない）、2連複は3連単の1・2着の組を足して作る。"""
    feats = feats or features.FEATURES
    X = df[feats]
    pw = m_win.predict(X).reshape(-1, 6)
    if pair_method == "stage":
        tri = stage.race_trifecta(stage_models, df, X, pw)
        pair = stage.pair_from_tri(tri)
        if adjust_params:  # 段階型では 2連複の鋭さ（C1b）だけを掛ける。1着確率・3連単は段階型の値のまま
            _, pair = adjust.apply(adjust_params, df, pw, pair)
        return {"nirenpuku": pair, "sanrenpuku": combos.trio_from_trifecta(tri), "sanrentan": tri}
    if pair_method == "win":
        pair = combos.pair_from_win(pw)
    else:
        pair = combos.pair_from_top2(m_top2.predict(X).reshape(-1, 6))
    if adjust_params:
        pw, pair = adjust.apply(adjust_params, df, pw, pair)
    tri = combos.trifecta_from_win(pw, g2, g3)
    return {"nirenpuku": pair, "sanrenpuku": combos.trio_from_trifecta(tri), "sanrentan": tri}


def evaluate(race_ids: np.ndarray, probs: np.ndarray, pays: dict, labels: list[str]) -> dict:
    """払戻のあるレースだけで評価。上位k組に正解が入る割合・対数損失・最上位組の当否と払戻。"""
    keep = np.array([rid in pays for rid in race_ids])
    race_ids, probs = race_ids[keep], probs[keep]
    win_mask = np.array([[lab in pays[rid] for lab in labels] for rid in race_ids])
    order = np.argsort(-probs, axis=1)
    top1 = order[:, 0]
    hit1 = win_mask[np.arange(len(top1)), top1]
    ret1 = np.array([pays[rid].get(labels[k], 0) for rid, k in zip(race_ids, top1)])
    res = {"n": len(race_ids), "logloss": float(-np.log(np.clip((probs * win_mask).sum(1), 1e-9, None)).mean())}
    for k in (1, 3, 5, 10, 20):
        res[f"top{k}"] = float(np.take_along_axis(win_mask, order[:, :k], axis=1).any(1).mean())
    base = labels.index(BASELINE_LABEL[len(labels)])
    res["baseline"] = float(win_mask[:, base].mean())
    res["_maxp"], res["_hit1"], res["_ret1"] = probs.max(1), hit1, ret1
    return res


BASELINE_LABEL = {15: "1-2", 20: "1-2-3", 120: "1-2-3"}


def pick_threshold_by_hit(maxp: np.ndarray, hit: np.ndarray, target: float) -> float:
    """推奨レースの的中率が target 以上になる最小のしきい値（＝推奨数が最大）を選ぶ。"""
    for t in np.arange(0.01, 0.95, 0.005):
        sel = maxp >= t
        if sel.mean() < MIN_RECOMMEND_SHARE:
            break
        if hit[sel].mean() >= target:
            return round(float(t), 3)
    return round(float(np.quantile(maxp, 1 - MIN_RECOMMEND_SHARE)), 3)


def pick_threshold_by_share(maxp: np.ndarray, share: float) -> float:
    """確率が高い順に全レースの share だけ推奨になるしきい値（3連複・3連単。目標的中率は未定のため）。"""
    return round(float(np.quantile(maxp, 1 - share)), 3)


def recommend_stats(ev: dict, t: float) -> dict:
    sel = ev["_maxp"] >= t
    n = int(sel.sum())
    return {"races": n, "share": float(sel.mean()), "hit_rate": float(ev["_hit1"][sel].mean()) if n else None,
            "roi": float(ev["_ret1"][sel].sum() / (n * 100)) if n else None}


def main() -> None:
    con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    print("特徴量を作成中…", flush=True)
    df = keep_full_races(features.build(con, config.FULL_START, config.FULL_END))
    d = df["race_date"]
    inner_tr = df[d <= INNER_END]
    inner_va = df[(d >= INNER_START) & (d <= config.TRAIN_END)]
    train = df[d <= config.TRAIN_END]
    test = df[d >= config.VALID_START]
    print(f"行数 内側学習 {len(inner_tr):,} / 内側検証 {len(inner_va):,} / 本番学習 {len(train):,} / 検証 {len(test):,}")

    # 1) 内側：木の本数・2連複の変換方式・3連のγ・推奨しきい値を決める
    m_win_i = fit(inner_tr, "y_win", inner_va)
    m_top2_i = fit(inner_tr, "y_top2", inner_va)
    inner_ids = to_matrix(inner_va, "race_id")[:, 0]
    pays_i = {bt: payouts(con, INNER_START, config.TRAIN_END, name) for bt, (name, _) in combos.BET_TYPES.items()}
    labels = {bt: labs for bt, (_, labs) in combos.BET_TYPES.items()}

    pair_ll = {m: evaluate(inner_ids, all_probs(inner_va, m_win_i, m_top2_i, m, 1, 1)["nirenpuku"],
                           pays_i["nirenpuku"], labels["nirenpuku"])["logloss"] for m in ("win", "top2")}
    pair_method = min(pair_ll, key=pair_ll.get)
    pw_inner = m_win_i.predict(inner_va[features.FEATURES]).reshape(-1, 6)
    gamma_ll = {}
    for g2, g3 in itertools.product(GAMMA_GRID, GAMMA_GRID):
        tri = combos.trifecta_from_win(pw_inner, g2, g3)
        gamma_ll[(g2, g3)] = evaluate(inner_ids, tri, pays_i["sanrentan"], labels["sanrentan"])["logloss"]
    g2, g3 = min(gamma_ll, key=gamma_ll.get)
    inner_probs = all_probs(inner_va, m_win_i, m_top2_i, pair_method, g2, g3)
    inner_ev = {bt: evaluate(inner_ids, inner_probs[bt], pays_i[bt], labels[bt]) for bt in labels}
    th = {"nirenpuku": pick_threshold_by_hit(inner_ev["nirenpuku"]["_maxp"], inner_ev["nirenpuku"]["_hit1"], TARGET_HIT)}
    share = float((inner_ev["nirenpuku"]["_maxp"] >= th["nirenpuku"]).mean())  # 2連複と同じ割合を推奨にする
    for bt in ("sanrenpuku", "sanrentan"):
        th[bt] = pick_threshold_by_share(inner_ev[bt]["_maxp"], share)
    print(f"木の本数 win={m_win_i.best_iteration} top2={m_top2_i.best_iteration} / 2連複の方式={pair_method} "
          f"/ 3連単のγ=({g2},{g3}) / 推奨しきい値={th} / 推奨の割合(内側)={share:.1%}")

    # 2) 本番：学習期間全体で学習し直し、直近1年で1回だけ評価
    m_win = fit(train, "y_win", rounds=m_win_i.best_iteration)
    m_top2 = fit(train, "y_top2", rounds=m_top2_i.best_iteration)
    test_ids = to_matrix(test, "race_id")[:, 0]
    pays_t = {bt: payouts(con, config.VALID_START, config.FULL_END, name) for bt, (name, _) in combos.BET_TYPES.items()}
    probs_t = all_probs(test, m_win, m_top2, pair_method, g2, g3)
    ev = {bt: evaluate(test_ids, probs_t[bt], pays_t[bt], labels[bt]) for bt in labels}

    print("\n## 全レースでの成績（検証期間・直近1年）")
    print("| 券種 | レース | 1位の組 的中率 | 基準（毎回1-2 / 1-2-3） | 上位3組 | 上位10組 | 上位20組 | 対数損失 |")
    print("|---|---|---|---|---|---|---|---|")
    for bt, e in ev.items():
        print(f"| {combos.BET_TYPES[bt][0]} | {e['n']:,} | {e['top1']:.1%} | {e['baseline']:.1%} | {e['top3']:.1%} | "
              f"{e['top10']:.1%} | {e['top20']:.1%} | {e['logloss']:.4f} |")

    print("\n## 推奨レース（1位の組の確率がしきい値以上、検証期間）")
    print("| 券種 | しきい値 | 推奨レース数 | 全体に占める割合 | 的中率 | 回収率 |\n|---|---|---|---|---|---|")
    rec = {}
    for bt, e in ev.items():
        rec[bt] = recommend_stats(e, th[bt])
        r = rec[bt]
        print(f"| {combos.BET_TYPES[bt][0]} | {th[bt]:.3f} | {r['races']:,} | {r['share']:.1%} | "
              f"{r['hit_rate']:.1%} | {r['roi']:.1%} |")

    print("\n## しきい値を変えた場合（3連複・3連単、検証期間）\n| 券種 | 全体に占める割合 | しきい値 | 的中率 |\n|---|---|---|---|")
    for bt in ("sanrenpuku", "sanrentan"):
        for q in (0.30, 0.14, 0.05, 0.01):
            t = float(np.quantile(ev[bt]["_maxp"], 1 - q))
            r = recommend_stats(ev[bt], t)
            print(f"| {combos.BET_TYPES[bt][0]} | {r['share']:.0%} | {t:.3f} | {r['hit_rate']:.1%} |")

    imp = pd.Series(m_top2.feature_importance("gain"), index=features.FEATURES).sort_values(ascending=False)
    print("\n## 効いている特徴量（2着以内モデル、上位15）\n| 特徴量 | 寄与(%) |\n|---|---|")
    for name, v in (imp / imp.sum()).head(15).items():
        print(f"| {name} | {v:.1%} |")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # LightGBM の save_model は日本語を含むパスに書けないため、文字列にして Python 側で保存する
    (MODEL_DIR / "win.txt").write_text(m_win.model_to_string(), encoding="utf-8")
    (MODEL_DIR / "top2.txt").write_text(m_top2.model_to_string(), encoding="utf-8")
    strip = lambda e: {k: v for k, v in e.items() if not k.startswith("_")}  # noqa: E731
    (MODEL_DIR / "meta.json").write_text(json.dumps({
        "method": pair_method, "gamma": [g2, g3], "features": features.FEATURES,
        "train_range": [config.FULL_START, config.TRAIN_END], "valid_range": [config.VALID_START, config.FULL_END],
        "iterations": {"win": m_win_i.best_iteration, "top2": m_top2_i.best_iteration},
        "bet_types": {bt: {"threshold": th[bt], "valid": strip(ev[bt]), "recommended_valid": rec[bt]} for bt in ev},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nモデル保存: {MODEL_DIR}")


if __name__ == "__main__":
    main()
