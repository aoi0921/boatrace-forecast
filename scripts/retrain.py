"""月1回の学び直し：新しいデータを足してモデルを作り直し、models/candidate/ に「候補」として置く。

本番のモデル（models/ 直下）は書き換えない。差し替えはユーザーの了承後に scripts/promote_model.py で行う
（2026-12-08 ユーザー決定：月1回・直近1年も含めて学び直す・報告→了承後に差し替え）。

やること（T＝競走成績がそろっている最新の日）
  A. 検証：直近1年（T-1年+1日〜T）を除いた過去2年で学習し、直近1年で1回だけ評価する。
           木の本数・2連複の変換方式・3連単のγ・推奨しきい値は、学習期間の最後の半年で決める（今と同じ方式）。
           → この数字が「この作り方で作ったモデルの実力」の目安。サイトの検証の成績にもこれを載せる。
  B. 本番候補：同じ作り方で、T までの直近2年で学習し直す（最新の傾向を入れる）。
           B そのものの成績は、差し替え後の答え合わせ（state/track.csv）で確かめる。
  比較：今の本番モデルの学習期間が直近1年と重ならないときは、同じ直近1年で今のモデルも評価して並べる。

ランダム分割はしない。特徴量はすべてレース前に分かる情報（features.py）のみ。

実行: uv run python scripts/retrain.py
      （毎月の自動の学び直し scripts/monthly_retrain.py は引数なしで呼ぶ＝今までどおり決まり手の列なし）

引数（2026-12-18 追加。決まり手の傾向の候補づくり用。どれも省略時は今までと同じ動き）
  --technique   特徴量を FEATURES＋TECH_FEATURES（決まり手の傾向。src/boatrace/technique.py）にして学習する。
                比べるため、同じ期間・同じ手順で決まり手なしの A も作り、報告に並べる（判定にも入れる）。
  --db PATH     読むデータバンク（読み取り専用）。本番のファイルを長く読まないよう、写しを指定するため。
  --no-growth   成長記録（state/growth_log.json・site/data/growth.json）を書き換えない。
  --cache DIR   特徴量の表と、決まり手なしの A の成績を DIR に保存し、やり直すときに使う（続きから）。
"""
import argparse
import pickle
import json
import shutil
import sqlite3
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from boatrace import adjust, calib, combos, config, features, growth, predict, stage  # noqa: E402
from eval_ana import N_ANA, ROUGH_LINE  # noqa: E402
from train_model import (GAMMA_GRID, PARAMS, all_probs, evaluate, fit, keep_full_races,  # noqa: E402
                         payouts, pick_threshold_by_share, recommend_stats, to_matrix)

TRAIN_DAYS = 365 * 2   # 学習に使う期間（今のモデルと同じ2年）
INNER_DAYS = 182       # 設定を決めるための内側検証（学習期間の最後の半年）
VALID_DAYS = 365       # 検証（直近1年）
CANDIDATE_DIR = config.MODEL_DIR / "candidate"
PASS_NIRENPUKU = 0.40  # 合格ライン：2連複の推奨レースの的中率（CLAUDE.md の目的）
RECOMMEND_SHARE = 0.15  # 推奨レースの割合：設定を決める半年で全体の約15%になるしきい値（2026-12-08 ユーザー決定）
LABELS = {bt: labs for bt, (_, labs) in combos.BET_TYPES.items()}
# 確率の後からの補正（予想AI 段階3。2026-12-09 ユーザー決定で採用）。C1b＝2連複の確率の鋭さだけ。
# 他の案（1着確率の鋭さ・場ごとの1コース・4〜6コース）は検証で目安を満たさなかった（docs/experiments.md）
ADJUST_PARTS = ("c1b",)
# 2連複の作り方の候補。学習期間の最後の半年で、2連複の対数損失（補正の前）が最も小さいものを選ぶ。
# "stage"＝段階型（2着・3着を直接学ぶ。2026-12-15 実験2で採用候補。src/boatrace/stage.py）
PAIR_METHODS = ("win", "top2", "stage")
ROUGH_SHARE = 0.064  # 「荒れそう」の割合の目安（2026-12-09 に55%を決めたときの割合。しきい値の案を出すためだけ）


def last_complete_day(con) -> date:
    """2連複の払戻（＝競走成績）が入っている最新の日。今日の分は除く。"""
    row = con.execute(
        "SELECT MAX(r.race_date) FROM races r JOIN payouts p USING(race_id) "
        "WHERE p.bet_type='2連複' AND r.race_date < ?", (date.today().isoformat(),)).fetchone()
    return date.fromisoformat(row[0])


def fit_adjust(df: pd.DataFrame, m_win, m_top2, method: str, g2: float, g3: float, stage_models=None) -> dict:
    """補正の値を、学習期間の最後の半年（その半年を除いて学習したモデルにとっては学習外）で決める。
    失敗しても学び直しは止めず、補正なしで続ける。"""
    try:
        pw = m_win.predict(df[features.FEATURES]).reshape(-1, 6)
        pair = all_probs(df, m_win, m_top2, method, g2, g3, stage_models=stage_models)["nirenpuku"]
        return adjust.fit(df, pw, pair, (g2, g3), parts=ADJUST_PARTS)
    except Exception as e:  # noqa: BLE001
        print(f"  補正の当てはめに失敗（補正なしで続けます）: {e}", flush=True)
        return {}


def rough_info(probs: dict) -> dict:
    """「荒れそう」（本命が2着以内に入る確率が低いレース）の割合と、割合が ROUGH_SHARE になる線（案を出すため）。"""
    tri, pair = probs["sanrentan"], probs["nirenpuku"]
    win_p = np.zeros((len(tri), 6))
    for k, (i, _, _) in enumerate(combos.PERMS):
        win_p[:, i] += tri[:, k]
    fav = win_p.argmax(1)
    top2_p = np.zeros((len(pair), 6))
    for k, (i, j) in enumerate(combos.PAIRS):
        top2_p[:, i] += pair[:, k]
        top2_p[:, j] += pair[:, k]
    fp = top2_p[np.arange(len(fav)), fav]
    return {"share_at_current": float((fp < ROUGH_LINE).mean()), "current_line": ROUGH_LINE,
            "line_for_share": round(float(np.quantile(fp, ROUGH_SHARE)), 3), "target_share": ROUGH_SHARE}


def fit_stage(inner_tr, inner_va):
    """段階型の2着・3着モデル：本数は学習期間の最後の半年で決め（早めの打ち切り）、全期間で学習し直す。"""
    inner, full, iters = {}, {}, {}
    for k in stage.STAGES:
        m = stage.fit(inner_tr, features.FEATURES, features.CATEGORICAL, PARAMS, k, valid=inner_va)
        inner[f"stage{k}"], iters[f"stage{k}"] = m, m.best_iteration
        print(f"  段階型 stage{k}: 本数={m.best_iteration}", flush=True)
    return inner, iters


def build_settings(con, df: pd.DataFrame, start: date, end: date, methods=PAIR_METHODS) -> dict:
    """start〜end で学習する。設定（本数・方式・γ・しきい値）は最後の半年で決め、全期間で学習し直す。
    methods＝2連複の作り方の候補（比べるために1つに絞ることもできる）。"""
    d = df["race_date"]
    inner_start = end - timedelta(days=INNER_DAYS - 1)
    train = df[(d >= start.isoformat()) & (d <= end.isoformat())]
    inner_tr = train[train["race_date"] < inner_start.isoformat()]
    inner_va = train[train["race_date"] >= inner_start.isoformat()]
    m_win_i = fit(inner_tr, "y_win", inner_va)
    m_top2_i = fit(inner_tr, "y_top2", inner_va)
    ids = to_matrix(inner_va, "race_id")[:, 0]
    pays = {bt: payouts(con, inner_start.isoformat(), end.isoformat(), name) for bt, (name, _) in combos.BET_TYPES.items()}

    st_i, st_iters = fit_stage(inner_tr, inner_va) if "stage" in methods else ({}, {})
    pair_ll = {m: evaluate(ids, all_probs(inner_va, m_win_i, m_top2_i, m, 1, 1, stage_models=st_i)["nirenpuku"],
                           pays["nirenpuku"], LABELS["nirenpuku"])["logloss"] for m in methods}
    method = min(pair_ll, key=pair_ll.get)
    print(f"  2連複の作り方の比較（補正前の対数損失）: {pair_ll} → {method}", flush=True)
    pw = m_win_i.predict(inner_va[features.FEATURES]).reshape(-1, 6)
    gamma_ll = {(g2, g3): evaluate(ids, combos.trifecta_from_win(pw, g2, g3), pays["sanrentan"],
                                   LABELS["sanrentan"])["logloss"]
                for g2 in GAMMA_GRID for g3 in GAMMA_GRID}
    g2, g3 = min(gamma_ll, key=gamma_ll.get)
    adj = fit_adjust(inner_va, m_win_i, m_top2_i, method, g2, g3, stage_models=st_i)
    # 推奨のしきい値は、補正後の確率で決める
    probs = all_probs(inner_va, m_win_i, m_top2_i, method, g2, g3, adjust_params=adj, stage_models=st_i)
    ev = {bt: evaluate(ids, probs[bt], pays[bt], LABELS[bt]) for bt in LABELS}
    th = {bt: pick_threshold_by_share(ev[bt]["_maxp"], RECOMMEND_SHARE) for bt in LABELS}

    iters = {"win": m_win_i.best_iteration, "top2": m_top2_i.best_iteration}
    m_win = fit(train, "y_win", rounds=iters["win"])
    m_top2 = fit(train, "y_top2", rounds=iters["top2"])
    st_full = {}
    if method == "stage":  # 段階型を選んだときだけ、全期間で学習し直す
        iters.update(st_iters)
        st_full = {n: stage.fit(train, features.FEATURES, features.CATEGORICAL, PARAMS, int(n[-1]), rounds=st_iters[n])
                   for n in st_iters}
    rough = rough_info(probs)
    print(f"  荒れそう（設定の半年）: {rough}", flush=True)
    print(f"  学習 {start}〜{end}（{len(train) // 6:,}レース） 本数={iters} 方式={method} γ=({g2},{g3}) しきい値={th}",
          flush=True)
    print(f"  補正 {adj}", flush=True)
    return {"win": m_win, "top2": m_top2, **st_full, "method": method, "gamma": [g2, g3], "threshold": th,
            "fill": predict.fill_values(train),  # 展示前のレースの空欄に入れる値
            "adjust": adj, "iterations": iters, "train_range": [start.isoformat(), end.isoformat()],
            "pair_logloss_inner": pair_ll, "rough": rough}


def score(con, test: pd.DataFrame, boosters: dict, method: str, gamma: list, th: dict, start: date, end: date,
          feats: list[str] | None = None, adjust_params: dict | None = None) -> dict:
    """検証期間での成績（全レース・推奨レース・穴の候補）。feats＝そのモデルが学習した特徴量の一覧。
    adjust_params＝そのモデルの確率の補正（無ければ補正なし）。"""
    ids = to_matrix(test, "race_id")[:, 0]
    probs = all_probs(test, boosters["win"], boosters["top2"], method, *gamma, feats=feats, adjust_params=adjust_params,
                      stage_models=boosters)
    pays = {bt: payouts(con, start.isoformat(), end.isoformat(), name) for bt, (name, _) in combos.BET_TYPES.items()}
    ev = {bt: evaluate(ids, probs[bt], pays[bt], LABELS[bt]) for bt in LABELS}
    rec = {bt: recommend_stats(ev[bt], th[bt]) for bt in LABELS}
    return {"ev": ev, "rec": rec, "ana": ana_stats(ids, probs, pays, start, end),
            "calib": calib.rank_calib(ids, probs, pays, LABELS)}


def ana_stats(ids, probs: dict, pays: dict, start: date, end: date) -> dict:
    """穴の候補（本命を外した上位3組）の当たり。eval_ana.py と同じ定義。"""
    tri, pair = probs["sanrentan"], probs["nirenpuku"]
    win_p = np.zeros((len(ids), 6))
    for k, lab in enumerate(LABELS["sanrentan"]):
        win_p[:, int(lab[0]) - 1] += tri[:, k]
    fav = win_p.argmax(1) + 1
    top2_p = np.zeros((len(ids), 6))
    for k, lab in enumerate(LABELS["nirenpuku"]):
        for b in lab.split("-"):
            top2_p[:, int(b) - 1] += pair[:, k]
    rough = top2_p[np.arange(len(ids)), fav - 1] < ROUGH_LINE
    out = {"rough_line": ROUGH_LINE, "n_ana": N_ANA, "valid_range": [start.isoformat(), end.isoformat()],
           "rough_share": float(rough.mean()), "bet_types": {}}
    for bt, labels in LABELS.items():
        has_fav = np.array([[str(f) in lab.split("-") for lab in labels] for f in fav])
        order_ana = np.argsort(-np.where(has_fav, -1, probs[bt]), axis=1)[:, :N_ANA]
        for scope, mask in (("all", np.ones(len(ids), bool)), ("rough", rough)):
            n = hit = ret = nofav = 0
            for i in np.where(mask)[0]:
                pay = pays[bt].get(ids[i])
                if not pay:
                    continue
                n += 1
                picks = {labels[k] for k in order_ana[i]}
                nofav += not any(str(fav[i]) in w.split("-") for w in pay)
                hit += bool(set(pay) & picks)
                ret += sum(pay.get(x, 0) for x in picks)
            out["bet_types"].setdefault(bt, {})[scope] = {
                "races": n, "nofav": nofav / n if n else None, "ana_hit": hit / n if n else None,
                "ana_roi": ret / (n * N_ANA * 100) if n else None}
    return out


def write_candidate(A: dict, B: dict, sA: dict, v_start: date, T: date, out_dir: Path = CANDIDATE_DIR) -> None:
    """候補を保存する（本番は書き換えない）。方式 "stage" なら段階型の2着・3着のモデル（stage2.txt・stage3.txt）も。"""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    for name in ("win", "top2") + (predict.STAGE_FILES if B["method"] == "stage" else ()):
        (out_dir / f"{name}.txt").write_text(B[name].model_to_string(), encoding="utf-8")
    strip = lambda e: {k: v for k, v in e.items() if not k.startswith("_")}  # noqa: E731
    meta = {
        "method": B["method"], "gamma": B["gamma"], "features": list(features.FEATURES), "adjust": B["adjust"], "fill": B["fill"],
        "train_range": B["train_range"], "valid_range": [v_start.isoformat(), T.isoformat()],
        "valid_model_train_range": A["train_range"], "iterations": B["iterations"],
        "created_at": datetime.now().isoformat(timespec="minutes"),
        # 2連複の作り方の比較（B の最後の半年、補正前の対数損失）と「荒れそう」の割合・線の案（同じ半年）
        "pair_logloss_inner": B.get("pair_logloss_inner"), "rough_inner": B.get("rough"),
        # 検証の数字は A（直近1年を除いて学習したモデル）のもの。しきい値は B 自身の最後の半年で決めたもの
        "bet_types": {bt: {"threshold": B["threshold"][bt], "valid": strip(sA["ev"][bt]),
                           "recommended_valid": sA["rec"][bt]} for bt in LABELS},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "ana_valid.json").write_text(json.dumps(sA["ana"], ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "rank_calib.json").write_text(json.dumps(sA["calib"], ensure_ascii=False, indent=1), encoding="utf-8")


def table(title: str, s: dict) -> list[str]:
    lines = [f"### {title}", "| 券種 | レース | 1位の的中 | 上位10組 | 対数損失 | 推奨の割合 | 推奨の的中 |", "|---|---|---|---|---|---|---|"]
    for bt, e in s["ev"].items():
        r = s["rec"][bt]
        hit = f"{r['hit_rate']:.1%}" if r["hit_rate"] is not None else "-"
        lines.append(f"| {combos.BET_TYPES[bt][0]} | {e['n']:,} | {e['top1']:.1%} | {e['top10']:.1%} | "
                     f"{e['logloss']:.4f} | {r['share']:.1%} | {hit} |")
    return lines


def use_features(feats: list[str]) -> None:
    """学習に使う特徴量の一覧を、この実行の間だけ切り替える（features.py のファイルは変えない）。
    train_model.fit・stage.fit・all_probs は features.FEATURES を呼ぶたびに読むため、これで全体がそろう。"""
    features.FEATURES = list(feats)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="月1回の学び直し（候補を models/candidate/ に作る）")
    ap.add_argument("--technique", action="store_true", help="決まり手の傾向の列を足して学習する")
    ap.add_argument("--db", type=Path, default=None, help="読むデータバンク（省略で本番の data/boatrace.db）")
    ap.add_argument("--no-growth", action="store_true", help="成長記録を書き換えない")
    ap.add_argument("--cache", type=Path, default=None, help="途中の結果を置く場所（やり直すときに使う）")
    return ap.parse_args(argv)


def ref_table(meta: dict) -> list[str]:
    """今の本番モデルを作ったときの検証の数字（meta.json に残っているもの。検証期間が違うので参考）。"""
    lines = [f"### 参考：今の本番モデルを作ったときの検証の成績（検証 {meta['valid_range'][0]}〜{meta['valid_range'][1]}、"
             f"学習 {meta.get('valid_model_train_range', ['?', '?'])[0]}〜{meta.get('valid_model_train_range', ['?', '?'])[1]}）",
             "| 券種 | レース | 1位の的中 | 上位10組 | 対数損失 | 推奨の割合 | 推奨の的中 |", "|---|---|---|---|---|---|---|"]
    for bt, m in meta["bet_types"].items():
        e, r = m["valid"], m["recommended_valid"]
        lines.append(f"| {combos.BET_TYPES[bt][0]} | {e['n']:,} | {e['top1']:.1%} | {e['top10']:.1%} | {e['logloss']:.4f} | "
                     f"{r['share']:.1%} | {r['hit_rate']:.1%} |")
    return lines


def diff_table(s_new: dict, s_old: dict) -> list[str]:
    lines = ["### 差（決まり手あり − 決まり手なし。対数損失は負＝良い）",
             "| 券種 | 1位の的中 | 上位10組 | 対数損失 | 推奨の割合 | 推奨の的中 |", "|---|---|---|---|---|---|"]
    for bt in LABELS:
        a, b = s_new["ev"][bt], s_old["ev"][bt]
        ra, rb = s_new["rec"][bt], s_old["rec"][bt]
        hit = (ra["hit_rate"] or 0) - (rb["hit_rate"] or 0)
        lines.append(f"| {combos.BET_TYPES[bt][0]} | {(a['top1'] - b['top1']) * 100:+.2f}pt | "
                     f"{(a['top10'] - b['top10']) * 100:+.2f}pt | {a['logloss'] - b['logloss']:+.4f} | "
                     f"{(ra['share'] - rb['share']) * 100:+.2f}pt | {hit * 100:+.2f}pt |")
    return lines


def main(argv=None) -> int:
    args = parse_args(argv)
    # 出力を UTF-8 に固定（タスク スケジューラから動くと Windows の既定 cp932 になり、「✓」などで止まるため。2026-12-09）
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    db_path = args.db or config.DB_PATH
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    base_feats = list(features.FEATURES)
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    T = last_complete_day(con)
    v_start = T - timedelta(days=VALID_DAYS - 1)
    a_end = v_start - timedelta(days=1)
    a_start = a_end - timedelta(days=TRAIN_DAYS - 1)
    b_start = T - timedelta(days=TRAIN_DAYS - 1)
    print(f"最新の日 T={T} / 検証 {v_start}〜{T} / データバンク {db_path}"
          f"{' / 決まり手の列あり' if args.technique else ''}", flush=True)

    feat_cache = args.cache / f"features_{T}_{int(args.technique)}.pkl" if args.cache else None
    if feat_cache and feat_cache.exists():
        print(f"特徴量を読み込み中（{feat_cache}）…", flush=True)
        df = pd.read_pickle(feat_cache)
    else:
        print("特徴量を作成中…", flush=True)
        df = keep_full_races(features.build(con, a_start.isoformat(), T.isoformat(), technique=args.technique))
        if feat_cache:
            df.to_pickle(feat_cache)
    test = df[df["race_date"] >= v_start.isoformat()]

    # 決まり手ありのときは、同じ期間・同じ手順の「決まり手なし」の A も作って並べる
    sA0, A0 = None, None
    if args.technique:
        base_cache = args.cache / f"base_A_{T}.pkl" if args.cache else None
        if base_cache and base_cache.exists():
            with open(base_cache, "rb") as f:
                A0, sA0 = pickle.load(f)
            print(f"決まり手なしの A：保存済みを使用（{base_cache}）", flush=True)
        else:
            print("A0. 決まり手なしの検証用の学習（比べるため）", flush=True)
            use_features(base_feats)
            A0 = build_settings(con, df, a_start, a_end)
            sA0 = score(con, test, A0, A0["method"], A0["gamma"], A0["threshold"], v_start, T,
                        adjust_params=A0["adjust"])
            A0 = {k: v for k, v in A0.items() if k in ("method", "gamma", "threshold", "adjust", "iterations", "train_range")}
            if base_cache:
                with open(base_cache, "wb") as f:
                    pickle.dump((A0, sA0), f)
        use_features(base_feats + features.TECH_FEATURES)
        print(f"特徴量 {len(features.FEATURES)} 個（決まり手の {len(features.TECH_FEATURES)} 個を含む）", flush=True)

    print("A. 検証用の学習", flush=True)
    A = build_settings(con, df, a_start, a_end)
    sA = score(con, test, A, A["method"], A["gamma"], A["threshold"], v_start, T, adjust_params=A["adjust"])

    # 今の本番モデル（学習期間が検証期間と重ならないときだけ、同じ期間で比べる）
    cur_meta, cur_b = predict.load_models()
    sC = None
    if cur_meta["train_range"][1] < v_start.isoformat():
        sC = score(con, test, cur_b, cur_meta["method"], cur_meta["gamma"],
                   {bt: m["threshold"] for bt, m in cur_meta["bet_types"].items()}, v_start, T,
                   feats=cur_meta.get("features"), adjust_params=cur_meta.get("adjust"))

    print("B. 本番候補の学習", flush=True)
    B = build_settings(con, df, b_start, T)

    # 判定：合格ライン（2連複の推奨的中率40%以上）と、今のモデルより悪くないか（1位の的中・対数損失）
    rec2 = sA["rec"]["nirenpuku"]["hit_rate"] or 0
    checks = {"推奨2連複の的中率が40%以上": rec2 >= PASS_NIRENPUKU}
    if sC:
        for bt in LABELS:
            checks[f"{combos.BET_TYPES[bt][0]}の対数損失が今のモデル以下"] = sA["ev"][bt]["logloss"] <= sC["ev"][bt]["logloss"] + 1e-4
    if sA0:
        for bt in LABELS:
            checks[f"{combos.BET_TYPES[bt][0]}の対数損失が決まり手なしの A 以下"] = \
                sA["ev"][bt]["logloss"] <= sA0["ev"][bt]["logloss"] + 1e-4
    ok = all(checks.values())

    write_candidate(A, B, sA, v_start, T)

    lines = [f"# 学び直しの結果（{datetime.now():%Y-%m-%d %H:%M}）", "",
             f"- 最新の日 T = {T}。検証は {v_start}〜{T}（直近1年、ランダム分割なし）",
             f"- 検証用モデル A の学習 {A['train_range'][0]}〜{A['train_range'][1]}",
             f"- 本番候補 B の学習 {B['train_range'][0]}〜{B['train_range'][1]}（models/candidate/ に保存。本番はまだ差し替えていない）",
             f"- 今の本番モデルの学習 {cur_meta['train_range'][0]}〜{cur_meta['train_range'][1]}",
             f"- 確率の補正（段階3）：A {A['adjust'] or 'なし'} ／ B {B['adjust'] or 'なし'}",
             f"- 特徴量 {len(features.FEATURES)} 個{'（決まり手の傾向 TECH_FEATURES 18個を含む）' if args.technique else ''}",
             f"- A の設定：方式 {A['method']} 本数 {A['iterations']} しきい値 {A['threshold']}",
             f"- B の設定：方式 {B['method']} 本数 {B['iterations']} しきい値 {B['threshold']}"]
    if A0:
        lines += [f"- 決まり手なしの A の設定：方式 {A0['method']} 本数 {A0['iterations']} しきい値 {A0['threshold']} "
                  f"補正 {A0['adjust'] or 'なし'}"]
    lines += [""]
    lines += table("A（新しい作り方）の直近1年の成績", sA) + [""]
    if sA0:
        lines += table("決まり手なしの A（同じ期間・同じ手順）の直近1年の成績", sA0) + [""] + diff_table(sA, sA0) + [""]
    if sC:
        lines += table("今の本番モデルの同じ期間の成績", sC) + [""]
    else:
        lines += ["今の本番モデルは検証期間の一部を学習済みのため、同じ期間では比べていない。", ""]
        lines += ref_table(cur_meta) + [""]
    lines += ["### 判定"] + [f"- {'✓' if v else '✗'} {k}" for k, v in checks.items()]
    lines += ["", f"**{'差し替え候補として合格' if ok else '差し替えは見送りを推奨'}**（差し替えはユーザーの了承後に scripts/promote_model.py）"]
    report = "\n".join(lines) + "\n"
    (CANDIDATE_DIR / "report.md").write_bytes(report.encode("utf-8"))
    (config.DATA_DIR / "logs").mkdir(parents=True, exist_ok=True)
    (config.DATA_DIR / "logs" / f"retrain_{datetime.now():%Y%m%d}.md").write_bytes(report.encode("utf-8"))
    print(report, flush=True)
    # 成長記録（予想AI 段階4）に学び直しの結果を残す。失敗しても候補づくりは止めない
    if args.no_growth:
        print("成長記録は書き換えない（--no-growth）", flush=True)
        return 0
    try:
        growth.note_retrain(datetime.now().strftime("%Y-%m-%d"), [v_start.isoformat(), T.isoformat()],
                            {bt: sA["rec"][bt]["hit_rate"] or 0 for bt in LABELS},
                            {bt: sA["ev"][bt]["logloss"] for bt in LABELS},
                            {bt: sC["ev"][bt]["logloss"] for bt in LABELS} if sC else None, ok, B["adjust"])
        growth.write()
    except Exception as e:  # noqa: BLE001
        print(f"成長記録の更新に失敗: {e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
