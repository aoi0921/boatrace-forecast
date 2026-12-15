"""保存済みモデルで、指定日の全レースの券種ごとの組み合わせ確率を出す（サイト用）。"""
import json
import sqlite3

import lightgbm as lgb
import numpy as np

from boatrace import adjust, combos, config, features, stage

MODEL_DIR = config.MODEL_DIR

# 予想AIの所感に使う、レース内での順位（1＝いちばん良い）。数値そのもの（勝率・タイムなど出走表の項目）は
# 公開せず、レース前に分かる情報から作った「6艇の中で何番目か」だけを渡す。並び＝FACT_COLS の順。
FACT_COLS = ["course", "ex_time_rank", "st_rank", "nat_rate_rank", "motor_rank", "f30_top2_rank"]


def race_facts(g) -> list[list]:
    """1レース分（1〜6号艇の6行）→ 艇ごとの [進入コース, 展示タイム順位, 展示ST順位, 全国勝率順位, モーター順位, 直近30日の調子順位]。
    分からない値は None。"""
    out = []
    for _, row in g.iterrows():
        out.append([None if (c not in row or row[c] != row[c]) else int(row[c]) for c in FACT_COLS])
    return out


STAGE_FILES = ("stage2", "stage3")  # 方式 "stage"（段階型）のときだけ使う2着・3着のモデル


def load_models(model_dir=None) -> tuple[dict, dict[str, lgb.Booster]]:
    """meta.json とモデル。model_dir を省略すると本番（models/ 直下）。方式が "stage" なら stage2/stage3 も読む。"""
    d = MODEL_DIR if model_dir is None else model_dir
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    names = ("win", "top2") + (STAGE_FILES if meta["method"] == "stage" else ())
    # 日本語パスを LightGBM に直接渡せないため、文字列で読み込む
    boosters = {name: lgb.Booster(model_str=(d / f"{name}.txt").read_text(encoding="utf-8")) for name in names}
    return meta, boosters


def race_probs(meta: dict, boosters: dict, X, df=None) -> dict[str, np.ndarray]:
    """特徴量（6行＝1レースの並び）→ 券種 → (レース数, 組み合わせ数)。
    meta["adjust"] があれば、確率の後からの補正（予想AI 段階3。src/boatrace/adjust.py）を掛ける。
    df＝X と同じ並びの表（場・進入コース・順位。場やコースの補正と、方式 "stage" のときに必要）。
    方式 "stage"：3連単＝段階型（src/boatrace/stage.py）、2連複＝その3連単から作って補正 C1b を掛ける。"""
    pw = boosters["win"].predict(X).reshape(-1, 6)
    if meta["method"] == "stage":
        tri = stage.race_trifecta(boosters, df, X, pw)
        pair = stage.pair_from_tri(tri)
        if meta.get("adjust"):
            _, pair = adjust.apply(meta["adjust"], df, pw, pair)
        return {"nirenpuku": pair, "sanrenpuku": combos.trio_from_trifecta(tri), "sanrentan": tri}
    if meta["method"] == "win":
        pair = combos.pair_from_win(pw)
    else:
        pair = combos.pair_from_top2(boosters["top2"].predict(X).reshape(-1, 6))
    if meta.get("adjust"):
        pw, pair = adjust.apply(meta["adjust"], df, pw, pair)
    tri = combos.trifecta_from_win(pw, *meta["gamma"])
    return {"nirenpuku": pair, "sanrenpuku": combos.trio_from_trifecta(tri), "sanrentan": tri}


def predict_day(con: sqlite3.Connection, day: str, scratched: dict[str, set[int]] | None = None,
                model_dir=None) -> list[dict]:
    """1日分の予測。戻り値は1レース1要素:
    {race_id, venue_code, venue_name, race_no, probs{券種: 確率}, has_exhibition, scratched}。
    scratched: race_id → 欠場の艇番（manual_input.csv から）。model_dir：省略で本番（候補の確認用に変えられる）。"""
    scratched = scratched or {}
    meta, boosters = load_models(model_dir)
    df = features.build(con, day, day, require_result=False)
    ok = df.groupby("race_id")["boat_no"].transform(lambda s: sorted(s) == [1, 2, 3, 4, 5, 6])
    df = df[ok].sort_values(["race_id", "boat_no"]).reset_index(drop=True)
    if df.empty:
        return []
    # モデルが学習したときの特徴量の一覧で予測する（特徴量を増やしても、差し替え前のモデルが動くように）
    probs = race_probs(meta, boosters, df[meta.get("features", features.FEATURES)], df)
    per_race = df.groupby("race_id", sort=True).agg(
        venue_code=("venue_code", "first"), race_no=("race_no", "first"),
        n_exhibited=("exhibition_time", lambda s: int(s.notna().sum())),
    )
    out = []
    for n, (rid, row) in enumerate(per_race.iterrows()):
        vc = int(row["venue_code"])
        gone = scratched.get(rid, set())
        p = {bt: combos.drop_boats(np.asarray(probs[bt][n], dtype=float), combos.BET_TYPES[bt][1], gone)
             for bt in combos.BET_TYPES}
        out.append({"race_id": rid, "venue_code": vc, "venue_name": config.VENUES[vc], "race_no": int(row["race_no"]),
                    "probs": p, "has_exhibition": int(row["n_exhibited"]) >= 6 - len(gone), "scratched": sorted(gone),
                    "facts": race_facts(df[df["race_id"] == rid])})
    return out
