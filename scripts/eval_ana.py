"""穴予想（本命抜きの買い目）を直近1年（検証期間）で確かめる。

本命＝予測でいちばん1着に近い艇。穴の候補＝本命を含まない組み合わせのうち、確率が高い順の上位3組。
荒れそう＝本命が2着以内に入る確率が ROUGH_LINE 未満のレース（しきい値は検証データを見ずに先に決めた値）。
使うモデルは本番と同じもの（学習期間＝検証期間より前）なので、検証期間の答えは混ざらない。

実行: uv run python scripts/eval_ana.py
"""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from boatrace import calib, combos, config, features, predict  # noqa: E402
from train_model import keep_full_races, payouts, to_matrix  # noqa: E402

ROUGH_LINE = 0.50  # 本命が2着以内に入る確率がこれ未満なら「荒れそう」
N_ANA = 3          # 穴の候補の数


def main() -> None:
    con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    meta, boosters = predict.load_models()
    df = keep_full_races(features.build(con, config.VALID_START, config.FULL_END))
    X = df[meta.get("features", features.FEATURES)]
    pw = boosters["win"].predict(X).reshape(-1, 6)
    pair = (combos.pair_from_win(pw) if meta["method"] == "win"
            else combos.pair_from_top2(boosters["top2"].predict(X).reshape(-1, 6)))
    tri = combos.trifecta_from_win(pw, *meta["gamma"])
    probs = {"nirenpuku": pair, "sanrenpuku": combos.trio_from_trifecta(tri), "sanrentan": tri}
    ids = to_matrix(df, "race_id")[:, 0]

    # 本命と、本命が2着以内に入る確率（2連複の確率から）
    win_p = np.zeros((len(ids), 6))
    for k, lab in enumerate(combos.BET_TYPES["sanrentan"][1]):
        win_p[:, int(lab[0]) - 1] += tri[:, k]
    fav = win_p.argmax(1) + 1
    top2_p = np.zeros((len(ids), 6))
    for k, lab in enumerate(combos.BET_TYPES["nirenpuku"][1]):
        for b in lab.split("-"):
            top2_p[:, int(b) - 1] += pair[:, k]
    fav_top2 = top2_p[np.arange(len(ids)), fav - 1]
    rough = fav_top2 < ROUGH_LINE

    print(f"検証期間 {config.VALID_START}〜{config.FULL_END} / {len(ids):,}レース")
    print(f"本命が1号艇の割合 {np.mean(fav == 1):.1%} / 荒れそう（本命の2着以内確率<{ROUGH_LINE:.0%}）"
          f" {rough.sum():,}レース（{rough.mean():.1%}）\n")
    all_pays = {}
    out = {"rough_line": ROUGH_LINE, "n_ana": N_ANA, "valid_range": [config.VALID_START, config.FULL_END],
           "rough_share": float(rough.mean()), "bet_types": {}}
    print("| 券種 | 対象 | レース | 本命が絡まない決着 | 穴の候補3組の的中率 | 穴の回収率 | 予測上位3組の的中率 | 上位3組の回収率 |")
    print("|---|---|---|---|---|---|---|---|")
    for bt, (name, labels) in combos.BET_TYPES.items():
        pays = payouts(con, config.VALID_START, config.FULL_END, name)
        all_pays[bt] = pays
        has_fav = np.array([[str(f) in lab.split("-") for lab in labels] for f in fav])
        p = probs[bt]
        order_all = np.argsort(-p, axis=1)
        p_ana = np.where(has_fav, -1, p)
        order_ana = np.argsort(-p_ana, axis=1)[:, :N_ANA]
        for scope, mask in (("全レース", np.ones(len(ids), bool)), ("荒れそう", rough)):
            n = hit_a = hit_t = ret_a = ret_t = nofav = 0
            for i in np.where(mask)[0]:
                pay = pays.get(ids[i])
                if not pay:
                    continue
                n += 1
                win = set(pay)
                nofav += not any(str(fav[i]) in w.split("-") for w in win)
                a = [labels[k] for k in order_ana[i]]
                t = [labels[k] for k in order_all[i, :N_ANA]]
                hit_a += bool(win & set(a))
                hit_t += bool(win & set(t))
                ret_a += sum(pay.get(x, 0) for x in a)
                ret_t += sum(pay.get(x, 0) for x in t)
            cost = n * N_ANA * 100
            out["bet_types"].setdefault(bt, {})["all" if scope == "全レース" else "rough"] = {
                "races": n, "nofav": nofav / n, "ana_hit": hit_a / n, "ana_roi": ret_a / cost,
                "top_hit": hit_t / n, "top_roi": ret_t / cost}
            print(f"| {name} | {scope} | {n:,} | {nofav / n:.1%} | {hit_a / n:.1%} | {ret_a / cost:.1%} | "
                  f"{hit_t / n:.1%} | {ret_t / cost:.1%} |")
    # サイトに載せる検証結果（回収率はサイトには出さない。払戻を含むため手元の確認用）
    (config.MODEL_DIR / "ana_valid.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    # 予測順位ごとの実際の的中率（予想AIが「過去1年の実績」として使う）
    rc = calib.rank_calib(ids, probs, all_pays, {bt: labels for bt, (_, labels) in combos.BET_TYPES.items()})
    (config.MODEL_DIR / "rank_calib.json").write_text(json.dumps(rc, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
