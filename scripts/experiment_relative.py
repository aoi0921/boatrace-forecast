"""実験（2026-12-18）：艇どうしの相対的な力の特徴量。その1：特徴量・リーク確認・学習。

背景：3連単の現状分析（C:\\Users\\USER\\Documents\\リサーチ\\2026-12-18_3連単の的中率の現状分析.md）で、
1コースが2・3コースより強いほど1着確率を低めに見ていた（勝率の差1以上で予測68.4%→実際71.7%）。
今の特徴量は6艇の中の順位・平均との差はあるが、「1コースと、それを攻める2・3コースの差」や「隣の艇との差」は無い。

足す特徴量（REL_FEATURES。すべて同じレースの、今の特徴量の列だけから作る＝レース前に分かる値だけ）
  1コースと2・3コースの力の差（レースで共通。全艇に同じ値。正＝1コースが強い）
    rc1_nat   全国勝率             1コース − max(2・3コース)
    rc1_f30   直近30日の2着以内率   1コース − max(2・3コース)
    rc1_m30   モーターの直近30日の2着以内率 1コース − max(2・3コース)
    rc1_avgst 期別の平均ST         min(2・3コース) − 1コース（小さいほど強いので向きを逆に）
    rc1_ext   展示タイム           min(2・3コース) − 1コース
    rc1_exst  展示ST               min(2・3コース) − 1コース
  隣の艇との差（正＝自分が速い。隣がいなければ欠損）
    nb_in_exst / nb_in_ext    内側の艇（course−1）の展示ST・展示タイム − 自分
    nb_out_exst / nb_out_ext  外側の艇（course+1）の展示ST・展示タイム − 自分
  自分と、ほかの5艇のうち最も強い艇との差（正＝自分が一番強い）
    top_nat / top_f30         自分 − max(ほかの5艇)
  コースは features.py と同じ「展示の進入（なければ艇番）」。同じコースの艇が2艇あるレースは最初の艇を使う。
段階型の2着・3着モデル（stage.cond_frame）は変えない。新しい列は X（候補の艇の行）に入るので、
レース共通の差・候補の艇の差はそのまま2着・3着モデルにも渡る（先に入った艇の値は今の W_COLS のまま）。

期間：学習 2023-12-16〜2025-12-14／検証 2025-12-15〜2026-12-14（今の本番の検証と同じ）。
手順：retrain.build_settings をそのまま使い、方式は stage に固定（methods=("stage",)）。本数・補正 b・推奨しきい値は
学習期間の最後の182日だけで決める。案ごとに features.FEATURES を実行中だけ差し替える（ファイルは変えない）。
乱数の種 42・1・2 で base（今の特徴量）と rel（＋REL_FEATURES）を作る。

データ：写しのデータバンク（読み取り専用）。本番のファイル・models/ 直下・candidate は触らない。

実行（.venv/Scripts/python.exe）:
  scripts/experiment_relative.py feat           … 特徴量を作って保存
  scripts/experiment_relative.py check          … リーク確認（check.log）
  scripts/experiment_relative.py train          … base・rel × 種3つを学習・予測（済んだものは飛ばす＝続きから）
出力: models/experiments/relative/
"""
import pickle
import shutil
import sqlite3
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from boatrace import config, features  # noqa: E402
import retrain as R  # noqa: E402
import train_model as TM  # noqa: E402
from train_model import all_probs, keep_full_races, to_matrix  # noqa: E402

DB_COPY = Path(r"C:\Users\USER\AppData\Local\Temp\claude\s\166112368231\scratchpad\tri_analysis\boatrace_copy.db")
WORK = Path(r"C:\Users\USER\AppData\Local\Temp\claude\s\166112368231\scratchpad\relative")
OUT = config.MODEL_DIR / "experiments" / "relative"
FEAT_PKL = OUT / "features.pkl"
A_START, A_END = date(2023, 12, 16), date(2025, 12, 14)
V_START, T_END = date(2025, 12, 15), date(2026, 12, 14)
SEEDS = (42, 1, 2)
THREADS = 10
BASE = list(features.FEATURES)
REL_FEATURES = ["rc1_nat", "rc1_f30", "rc1_m30", "rc1_avgst", "rc1_ext", "rc1_exst",
                "nb_in_exst", "nb_in_ext", "nb_out_exst", "nb_out_ext", "top_nat", "top_f30"]
VARIANTS = {"base": BASE, "rel": BASE + REL_FEATURES}
# 新しい特徴量の材料（どれも features.FEATURES に入っているレース前の列）
INPUTS = ["course", "nat_win_rate", "f30_top2_rate", "m30_top2_rate", "p_avg_st", "exhibition_time", "bi_exhibit_st"]
KEEP = ["race_id", "race_date", "boat_no", "res_rank", "y_win", "y_top2"]


def log(m: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)


def connect(path: Path = DB_COPY):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


# ---------------------------------------------------------------- 特徴量
def relative_features(src: pd.DataFrame) -> pd.DataFrame:
    """src＝1レース6行（艇番順）に並んだ INPUTS の列だけの表。戻り値＝REL_FEATURES の表（同じ行の並び）。
    res_ や y_ の列は受け取らない（受け取ったら止める）。"""
    assert not [c for c in src.columns if c.startswith(("res_", "y_"))], "結果の列が混ざっています"
    assert len(src) % 6 == 0
    n = len(src) // 6
    m = {c: src[c].to_numpy(float).reshape(n, 6) for c in INPUTS}
    crs = m["course"]
    out = {}

    def at_course(k):
        """(n,6)：各レースで course==k の最初の艇の位置（いなければ -1）。"""
        hit = crs == k
        return np.where(hit.any(1), hit.argmax(1), -1)

    i1 = at_course(1)
    m23 = (crs == 2) | (crs == 3)
    rows = np.arange(n)
    with np.errstate(all="ignore"):
        for name, col, higher in (("nat", "nat_win_rate", True), ("f30", "f30_top2_rate", True),
                                  ("m30", "m30_top2_rate", True), ("avgst", "p_avg_st", False),
                                  ("ext", "exhibition_time", False), ("exst", "bi_exhibit_st", False)):
            v = m[col]
            v1 = np.where(i1 >= 0, v[rows, np.maximum(i1, 0)], np.nan)
            vv = np.where(m23, v, np.nan)
            allnan = np.isnan(vv).all(1)
            best = np.full(n, np.nan)
            if higher:
                best[~allnan] = np.nanmax(vv[~allnan], axis=1)
                g = v1 - best
            else:
                best[~allnan] = np.nanmin(vv[~allnan], axis=1)
                g = best - v1
            out[f"rc1_{name}"] = np.repeat(g, 6)
        # 隣の艇（内側＝course−1、外側＝course+1）
        for side, dk in (("in", -1), ("out", 1)):
            pos = np.full((n, 6), -1)
            for b in range(6):
                tgt = crs[:, b] + dk
                hit = crs == tgt[:, None]
                pos[:, b] = np.where(hit.any(1), hit.argmax(1), -1)
            for name, col in (("exst", "bi_exhibit_st"), ("ext", "exhibition_time")):
                v = m[col]
                nb = np.where(pos >= 0, np.take_along_axis(v, np.maximum(pos, 0), 1), np.nan)
                out[f"nb_{side}_{name}"] = (nb - v).ravel()
        # 自分 − ほかの5艇の最大
        for name, col in (("nat", "nat_win_rate"), ("f30", "f30_top2_rate")):
            v = m[col]
            oth = np.full((n, 6), np.nan)
            for b in range(6):
                o = np.delete(v, b, axis=1)
                ok = ~np.isnan(o).all(1)
                oth[ok, b] = np.nanmax(o[ok], axis=1)
            out[f"top_{name}"] = (v - oth).ravel()
    return pd.DataFrame(out, index=src.index)[REL_FEATURES]


def add_relative(df: pd.DataFrame) -> pd.DataFrame:
    rel = relative_features(df[INPUTS])
    return pd.concat([df.drop(columns=[c for c in REL_FEATURES if c in df]), rel], axis=1)


def cmd_feat() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = connect()
    log("今の特徴量を作成中（写しのデータバンク、2023-12-16〜2026-12-14）…")
    df = keep_full_races(features.build(con, A_START.isoformat(), T_END.isoformat()))
    log(f"{len(df) // 6:,} レース。相対的な力の特徴量を追加")
    df = add_relative(df)
    df = df[list(dict.fromkeys(KEEP + BASE + REL_FEATURES))]
    df.to_pickle(FEAT_PKL)
    log(f"保存 {FEAT_PKL}")
    desc = df[REL_FEATURES].describe().T[["count", "mean", "std", "min", "max"]]
    print(desc.to_string(), flush=True)


# ---------------------------------------------------------------- リーク確認
def cmd_check() -> None:
    lines = []

    def p(m=""):
        lines.append(m)
        print(m, flush=True)

    df = pd.read_pickle(FEAT_PKL)
    rng = np.random.default_rng(7)
    p(f"# リーク確認（{datetime.now():%Y-%m-%d %H:%M}）")
    # (0) 材料の列
    p(f"\n## (0) 材料の列\n- 新しい特徴量の材料：{INPUTS}（すべて features.FEATURES の列。res_・y_ を含まない：{not [c for c in INPUTS if c.startswith(('res_', 'y_'))]}）")
    p(f"- relative_features は res_・y_ の列を受け取ると止まる（assert）。REL_FEATURES に res_・y_ を含む名前は無い：{not [c for c in REL_FEATURES if c.startswith(('res_', 'y_'))]}")

    # (a1) ループで計算し直して照合（検証期間から300レース）
    races = df["race_id"].drop_duplicates()
    pick = rng.choice(len(races), 300, replace=False)
    bad = 0
    for k in pick:
        g = df.iloc[k * 6:(k + 1) * 6]
        rec = {}
        c = g["course"].tolist()

        def val(course, col):
            for i in range(6):
                if c[i] == course:
                    return g[col].iloc[i]
            return np.nan
        for name, col, hi in (("nat", "nat_win_rate", 1), ("f30", "f30_top2_rate", 1), ("m30", "m30_top2_rate", 1),
                              ("avgst", "p_avg_st", 0), ("ext", "exhibition_time", 0), ("exst", "bi_exhibit_st", 0)):
            v1 = val(1, col)
            cand = [g[col].iloc[i] for i in range(6) if c[i] in (2, 3) and not pd.isna(g[col].iloc[i])]
            if not cand or pd.isna(v1):
                rec[f"rc1_{name}"] = np.nan
            else:
                rec[f"rc1_{name}"] = v1 - max(cand) if hi else min(cand) - v1
        for i in range(6):
            exp = dict(rec)
            for side, dk in (("in", -1), ("out", 1)):
                for name, col in (("exst", "bi_exhibit_st"), ("ext", "exhibition_time")):
                    exp[f"nb_{side}_{name}"] = val(c[i] + dk, col) - g[col].iloc[i]
            for name, col in (("nat", "nat_win_rate"), ("f30", "f30_top2_rate")):
                oth = [g[col].iloc[j] for j in range(6) if j != i and not pd.isna(g[col].iloc[j])]
                exp[f"top_{name}"] = g[col].iloc[i] - max(oth) if oth else np.nan
            for f in REL_FEATURES:
                a, b = g[f].iloc[i], exp[f]
                if not ((pd.isna(a) and pd.isna(b)) or abs(a - b) < 1e-9):
                    bad += 1
    p(f"\n## (a1) 抜き取り300レースを、1艇ずつのループで計算し直して照合 → 不一致 {bad} 件")

    # (a2) 材料のうち過去の成績から作る列（f30_top2_rate・m30_top2_rate）を、レース日より前の走だけで数え直す
    con = connect()
    test_rows = df.index[df["race_date"] >= V_START.isoformat()]
    rows = rng.choice(test_rows, 200, replace=False)
    meta = pd.read_sql_query(
        "SELECT e.race_id, e.boat_no, e.toban, e.motor_no, r.venue_code FROM entries e JOIN races r USING(race_id) "
        f"WHERE e.race_id IN ({','.join('?' * len(rows))})", con,
        params=[df.at[i, "race_id"] for i in rows]).set_index(["race_id", "boat_no"])
    bad_f = bad_m = late = 0
    first_day = con.execute("SELECT MIN(race_date) FROM races").fetchone()[0]
    for i in rows:
        rid, b, d = df.at[i, "race_id"], int(df.at[i, "boat_no"]), df.at[i, "race_date"]
        mt = meta.loc[(rid, b)]
        lo = (date.fromisoformat(d) - timedelta(days=30)).isoformat()
        for kind, where, prm in (("f", "e.toban=?", [int(mt["toban"])]),
                                 ("m", "e.motor_no=? AND r.venue_code=?", [int(mt["motor_no"]), int(mt["venue_code"])])):
            h = con.execute(
                "SELECT r.race_date, e.res_rank, e.res_rank_text FROM entries e JOIN races r USING(race_id) "
                f"WHERE r.res_status='成立' AND {where} AND r.race_date >= ? AND r.race_date < ?",
                prm + [lo, d]).fetchall()
            late += sum(1 for x in h if x[0] >= d)
            st = [x for x in h if x[1] is not None or str(x[2] or "").strip()[:1] in ("F", "L", "S")]
            top2 = sum(1 for x in st if x[1] in (1, 2))
            exp = top2 / len(st) if st else np.nan
            if lo < first_day:
                exp = np.nan
            got = df.at[i, "f30_top2_rate" if kind == "f" else "m30_top2_rate"]
            ok = (pd.isna(got) and pd.isna(exp)) or (not pd.isna(got) and not pd.isna(exp) and abs(got - exp) < 1e-9)
            if not ok:
                if kind == "f":
                    bad_f += 1
                else:
                    bad_m += 1
                if bad_f + bad_m <= 5:
                    p(f"  不一致の例 {kind} {rid} {b}: 特徴量={got} 数え直し={exp}（{len(st)}走）")
    p(f"\n## (a2) 検証期間から抜き取った200艇の f30_top2_rate・m30_top2_rate を、窓 [D−30, D−1] の走だけで数え直し"
      f"\n- 不一致 選手 {bad_f} 件・モーター {bad_m} 件。使った過去走の日付がレース日以降の件数 {late}")

    # (b) 未来のデータを消した写しで作り直す
    WORK.mkdir(parents=True, exist_ok=True)
    tmp = WORK / "truncated.db"
    log("写しをさらに複製中（未来を消すため）…")
    shutil.copyfile(DB_COPY, tmp)
    w = sqlite3.connect(tmp)
    res_e = [r[1] for r in w.execute("PRAGMA table_info(entries)") if r[1].startswith("res_")]
    res_r = [r[1] for r in w.execute("PRAGMA table_info(races)") if r[1].startswith("res_")]
    days = ["2026-11-20", "2026-06-10", "2026-01-15"]  # 新しい日から順に（消す範囲を広げていく）
    full = connect()
    p("\n## (b) 未来を消したデータバンクで作り直し（その日より後のレースを削除し、その日のレースの res_ 列を空にする）")
    for d in days:
        before = features.build(full, d, d, require_result=False)
        before = add_relative(keep_full_races(before))
        w.execute("DELETE FROM entries WHERE race_id IN (SELECT race_id FROM races WHERE race_date > ?)", (d,))
        for tbl in ("payouts",):
            try:
                w.execute(f"DELETE FROM {tbl} WHERE race_id IN (SELECT race_id FROM races WHERE race_date >= ?)", (d,))
            except sqlite3.OperationalError:
                pass
        w.execute("DELETE FROM races WHERE race_date > ?", (d,))
        w.execute(f"UPDATE entries SET {', '.join(c + '=NULL' for c in res_e)} "
                  "WHERE race_id IN (SELECT race_id FROM races WHERE race_date = ?)", (d,))
        w.execute(f"UPDATE races SET {', '.join(c + '=NULL' for c in res_r)} WHERE race_date = ?", (d,))
        w.execute("DELETE FROM racer_periods WHERE available_from > ?", (d,))
        w.commit()
        after = add_relative(keep_full_races(features.build(w, d, d, require_result=False)))
        k = ["race_id", "boat_no"]
        mg = before.merge(after, on=k, suffixes=("", "_t"))
        diff = {}
        for f in REL_FEATURES + INPUTS:
            a, b = mg[f].to_numpy(float), mg[f + "_t"].to_numpy(float)
            diff[f] = int((~((np.isnan(a) & np.isnan(b)) | (np.abs(a - b) < 1e-9))).sum())
        p(f"- {d}：{len(mg) // 6} レース。不一致 新しい特徴量 {sum(diff[f] for f in REL_FEATURES)} 件・材料の列 "
          f"{sum(diff[f] for f in INPUTS)} 件 {'' if not any(diff.values()) else diff}")
    w.close()
    tmp.unlink()
    (OUT / "check.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"保存 {OUT / 'check.log'}")


# ---------------------------------------------------------------- 学習
def run_one(con, df, variant: str, seed: int) -> None:
    path = OUT / f"res_{variant}_s{seed}.pkl"
    if path.exists():
        log(f"{variant} 種{seed}：済み（飛ばす）")
        return
    features.FEATURES = VARIANTS[variant]      # 実行中だけ差し替え（ファイルは変えない）
    TM.PARAMS.update(seed=seed, num_threads=THREADS)
    log(f"{variant} 種{seed}：学習開始（特徴量 {len(features.FEATURES)} 個）")
    A = R.build_settings(con, df, A_START, A_END, methods=("stage",))
    test = df[df["race_date"] >= V_START.isoformat()].reset_index(drop=True)
    probs = all_probs(test, A["win"], A["top2"], A["method"], *A["gamma"], adjust_params=A["adjust"], stage_models=A)
    pw = A["win"].predict(test[features.FEATURES]).reshape(-1, 6)
    imp = {}
    for name in ("win", "stage2", "stage3"):
        m = A[name]
        imp[name] = pd.Series(m.feature_importance("gain"), index=m.feature_name())
    res = {"ids": to_matrix(test, "race_id")[:, 0], "pw": pw.astype(np.float32),
           "probs": {k: v.astype(np.float32) for k, v in probs.items()}, "threshold": A["threshold"],
           "adjust": A["adjust"], "iterations": A["iterations"], "train_range": A["train_range"],
           "features": list(features.FEATURES), "importance": imp, "seed": seed}
    with open(path, "wb") as f:
        pickle.dump(res, f)
    log(f"{variant} 種{seed}：保存 {path.name} 本数={A['iterations']} 補正={A['adjust']} しきい値={A['threshold']}")


def cmd_train(only: list[str]) -> None:
    con = connect()
    df = pd.read_pickle(FEAT_PKL)
    df = df[df["race_date"] <= T_END.isoformat()].reset_index(drop=True)
    for seed in SEEDS:
        for variant in VARIANTS:
            if only and variant not in only:
                continue
            run_one(con, df, variant, seed)
    log("すべて完了")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "feat":
        cmd_feat()
    elif cmd == "check":
        cmd_check()
    elif cmd == "train":
        cmd_train(sys.argv[2:])
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
