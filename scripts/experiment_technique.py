"""実験（2026-12-18）：選手の決まり手の傾向の特徴量。その1：特徴量・リーク確認・学習。

背景：3連単の現状分析（C:\\Users\\USER\\Documents\\リサーチ\\2026-12-18_3連単の的中率の現状分析.md）で、
外れの71%が1着の読み違い、まくり・差し・まくり差しで決まったレースの3連単1位の的中は0.8〜1.8%。
「攻める側」の材料（誰がまくれるか・誰が差せるか・1コースが逃げ損ねやすいか）を足して比べる。

足す特徴量（TECH_FEATURES、18個）。過去の結果は「レース日の前日まで・直近365日」の成立レースだけを数える。
コースは、数える側（過去のレース）は本番の進入 res_course、引く側（このレース）は展示の進入 course
（features.py と同じ。なければ艇番）。数え方（出走・1着）は form.py と同じ（style_form.load_history を使う）。
  選手×コース（このレースの course で引く）
    tk_n       出走数
    tk_nige    1コース：逃げで1着の率               （2〜6コースの行は空）
    tk_miss    1コース：1着を逃した率（逃げ損ね）   （2〜6コースの行は空）
    tk_makuri / tk_sashi / tk_mz  2〜6コース：まくり／差し／まくり差しで1着の率（1コースの行は空）
    tk_att     2〜6コース：上の3つの合計
    tk_beaten  全コース：1着以外で、勝った艇の決まり手が差し・まくり・まくり差しだった率（攻められて負けた率）
  率はすべて (回数 + k × 全体の率) / (出走 + k)。全体の率＝同じ窓の「全選手・同じコース」の率（未来を含まない）。
  k は学習期間（2023-12-16〜2025-12-14）の行だけで、その行の実際の結果に対する対数尤度が最大の値（K_GRID から）。
  隣の艇との組み合わせ（同じレースの6艇を course で並べる。同じコースが2艇なら艇番の若い方）
    nb_in_beaten      内側の艇（course−1）の tk_beaten（1コースの行は空）
    nb_out_att        外側の艇（course+1）のまくり＋まくり差しの率（6コースの行は空）
    race_c1_nige      1コースの艇の tk_nige（6艇に同じ値）
    race_c1_miss      1コースの艇の tk_miss（6艇に同じ値）
    race_att_max234   2・3・4コースの艇の tk_att の最大（6艇に同じ値。1コースの艇から見た「攻めの強さ」）
    own_att_x_c1miss  自分の tk_att × race_c1_miss（2〜6コースの行だけ）
  場×コース×決まり手（直近365日、全選手）：vt_nige（1コースの行）、vt_makuri・vt_sashi・vt_mz（2〜6コースの行）
    全国の同じコースの率へ k で引き寄せ。

期間・手順は前回（experiment_relative.py）と同じ：学習 2023-12-16〜2025-12-14／検証 2025-12-15〜2026-12-14、
retrain.build_settings を方式 stage 固定で使い、本数・補正 b・推奨しきい値は学習期間の最後の182日で決める。
base（今の67個）は前回の res_base_s*.pkl（同じ特徴量表・同じ手順・同じ種）を写して使う。
データは写しのデータバンク（読み取り専用）。本番のファイル・models/ 直下・candidate は触らない。

実行（.venv/Scripts/python.exe）:
  scripts/experiment_technique.py feat   … 特徴量を作って保存（k を決めて k.json にも保存）
  scripts/experiment_technique.py check  … リーク確認（check.log）
  scripts/experiment_technique.py train  … tech × 種3つを学習・予測（済んだものは飛ばす＝続きから）
出力: models/experiments/technique/
"""
import json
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
from boatrace import config, features, style_form as SF  # noqa: E402
import experiment_relative as ER  # noqa: E402
from train_model import keep_full_races  # noqa: E402

DB_COPY = ER.DB_COPY
WORK = Path(r"C:\Users\USER\AppData\Local\Temp\claude\s\166112368231\scratchpad\technique")
OUT = config.MODEL_DIR / "experiments" / "technique"
FEAT_PKL = OUT / "features.pkl"
A_START, A_END, V_START, T_END = ER.A_START, ER.A_END, ER.V_START, ER.T_END
SEEDS = ER.SEEDS
K_GRID = [2, 5, 10, 20, 40, 80, 160, 320]
BASE = list(features.FEATURES)
TK = ["tk_nige", "tk_miss", "tk_makuri", "tk_sashi", "tk_mz", "tk_beaten"]
VT = ["vt_nige", "vt_makuri", "vt_sashi", "vt_mz"]
NB = ["nb_in_beaten", "nb_out_att", "race_c1_nige", "race_c1_miss", "race_att_max234", "own_att_x_c1miss"]
TECH_FEATURES = ["tk_n"] + TK + ["tk_att"] + NB + VT
VARIANTS = {"base": BASE, "tech": BASE + TECH_FEATURES}
VALS = ["started", "win", "w_nige", "w_makuri", "w_sashi", "w_mz", "beaten", "miss"]
# 率 → 分子の列（分母はどれも started）
NUM = {"tk_nige": "w_nige", "tk_miss": "miss", "tk_makuri": "w_makuri", "tk_sashi": "w_sashi", "tk_mz": "w_mz",
       "tk_beaten": "beaten", "vt_nige": "w_nige", "vt_makuri": "w_makuri", "vt_sashi": "w_sashi", "vt_mz": "w_mz"}
ONLY_C1 = {"tk_nige", "tk_miss", "vt_nige"}
ONLY_C26 = {"tk_makuri", "tk_sashi", "tk_mz", "vt_makuri", "vt_sashi", "vt_mz"}
log = ER.log
connect = ER.connect


# ---------------------------------------------------------------- 回数と率
def load_history(con, end: str) -> pd.DataFrame:
    """end 日までの成立レースの全走（本番の進入が分かるもの）。数え方の印を付ける。"""
    h = SF.load_history(con, end)
    h = h.dropna(subset=["res_course"]).copy()
    h["course"] = h["res_course"].astype(int)
    h["miss"] = (h["started"].astype(bool) & (h["win"] == 0)).astype(int)
    h["venue_code"] = h["venue_code"].astype(int)
    return h


def counts(q: pd.DataFrame, h: pd.DataFrame) -> pd.DataFrame:
    """q（race_date, venue_code, toban, course）の各行の、窓 [D−365, D−1] の回数（選手×コース・全体×コース・場×コース）。"""
    q = q[["race_date", "venue_code", "toban", "course"]].copy().reset_index(drop=True)
    for c in ("venue_code", "toban", "course"):
        q[c] = q[c].astype(int)
    q["race_dt"] = pd.to_datetime(q["race_date"])
    q["s365"] = q["race_dt"] - pd.Timedelta(days=SF.WIN_DAYS)
    out = {}
    for pre, keys in (("n", ["toban", "course"]), ("p", ["course"]), ("v", ["venue_code", "course"])):
        w = SF.window(h, q, keys, VALS)
        for c in VALS:
            out[f"{pre}_{c}"] = w[c].to_numpy()
    return pd.DataFrame(out)


def rates(cn: pd.DataFrame, course: np.ndarray, k: dict) -> pd.DataFrame:
    """回数と k から、引き寄せた率（TK・VT）と tk_n・tk_att を作る。当てはまらないコースの行は空。"""
    r = pd.DataFrame(index=cn.index)
    r["tk_n"] = cn["n_started"].to_numpy()
    with np.errstate(all="ignore"):
        for name in TK + VT:
            col = NUM[name]
            prior = cn[f"p_{col}"] / cn["p_started"].replace(0, np.nan)
            src = "n" if name.startswith("tk_") else "v"
            v = SF.shrink(cn[f"{src}_{col}"], cn[f"{src}_started"], prior, k[name])
            v = np.where(np.isnan(prior), np.nan, v)
            if name in ONLY_C1:
                v = np.where(course == 1, v, np.nan)
            elif name in ONLY_C26:
                v = np.where(course >= 2, v, np.nan)
            r[name] = v
    r["tk_att"] = r["tk_makuri"] + r["tk_sashi"] + r["tk_mz"]
    return r


def targets(rank: np.ndarray, tech: pd.Series) -> dict:
    """choose_k 用：その行の実際の結果（学習期間の行だけで使う。特徴量には入れない）。"""
    t = tech.map(SF.TECH).to_numpy()
    win = rank == 1
    att = np.isin(t, ["sashi", "makuri", "mz"])
    y = {"tk_nige": win & (t == "nige"), "tk_miss": ~win, "tk_makuri": win & (t == "makuri"),
         "tk_sashi": win & (t == "sashi"), "tk_mz": win & (t == "mz"), "tk_beaten": (~win) & att}
    for a, b in (("vt_nige", "tk_nige"), ("vt_makuri", "tk_makuri"), ("vt_sashi", "tk_sashi"), ("vt_mz", "tk_mz")):
        y[a] = y[b]
    return y


def choose_k(cn, course, y, rows) -> dict:
    best, table = {}, {}
    for name in TK + VT:
        ll = {}
        for k in K_GRID:
            r = rates(cn, course, {n: k for n in TK + VT})[name].to_numpy()
            ok = rows & ~np.isnan(r)
            p = np.clip(r[ok], 1e-4, 1 - 1e-4)
            yy = y[name][ok].astype(float)
            ll[k] = float(np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p)))
        best[name] = max(ll, key=ll.get)
        table[name] = ll
    return best, table


# ---------------------------------------------------------------- 隣の艇との組み合わせ
def relations(course: np.ndarray, r: pd.DataFrame) -> pd.DataFrame:
    """6行ずつ1レース（艇番順）。course と率 r から NB の列を作る。"""
    n = len(course) // 6
    c = course.reshape(n, 6).astype(int)
    rows = np.arange(n)
    col = lambda x: np.asarray(x, dtype=float).reshape(n, 6)  # noqa: E731
    vals = {"beaten": col(r["tk_beaten"]), "out": col(r["tk_makuri"]) + col(r["tk_mz"]), "att": col(r["tk_att"]),
            "nige": col(r["tk_nige"]), "miss": col(r["tk_miss"])}
    by_c = {}
    for name, v in vals.items():
        m = np.full((n, 8), np.nan)          # 0〜7（0 と 7 は番兵）
        for b in range(5, -1, -1):           # 同じコースが2艇なら艇番の若い方が残る
            m[rows, c[:, b]] = v[:, b]
        by_c[name] = m
    o = {"nb_in_beaten": by_c["beaten"][rows[:, None], c - 1],
         "nb_out_att": by_c["out"][rows[:, None], c + 1]}
    c1n, c1m = by_c["nige"][:, 1], by_c["miss"][:, 1]
    a234 = by_c["att"][:, 2:5]
    with np.errstate(all="ignore"):
        mx = np.where(np.isnan(a234).all(1), np.nan, np.nanmax(np.where(np.isnan(a234), -1, a234), 1))
    o["race_c1_nige"] = np.repeat(c1n[:, None], 6, 1)
    o["race_c1_miss"] = np.repeat(c1m[:, None], 6, 1)
    o["race_att_max234"] = np.repeat(mx[:, None], 6, 1)
    o["own_att_x_c1miss"] = vals["att"] * o["race_c1_miss"]
    return pd.DataFrame({k: v.reshape(-1) for k, v in o.items()})[NB]


def add_technique(df: pd.DataFrame, h: pd.DataFrame, k: dict) -> pd.DataFrame:
    """df（6行ずつ1レース、艇番順。race_date, venue_code, toban, course）に TECH_FEATURES を足す。"""
    assert len(df) % 6 == 0
    cn = counts(df, h)
    course = df["course"].to_numpy(int)
    r = rates(cn, course, k)
    rel = relations(course, r)
    out = df.drop(columns=[c for c in TECH_FEATURES if c in df]).copy()
    for c in ["tk_n"] + TK + ["tk_att"] + VT:
        out[c] = r[c].to_numpy()
    for c in NB:
        out[c] = rel[c].to_numpy()
    return out


def attach_toban(con, df: pd.DataFrame) -> pd.DataFrame:
    t = pd.read_sql_query("SELECT e.race_id, e.boat_no, e.toban FROM entries e JOIN races r USING(race_id) "
                          "WHERE r.race_date BETWEEN ? AND ?", con, params=(A_START.isoformat(), T_END.isoformat()))
    out = df.merge(t, on=["race_id", "boat_no"], how="left")
    assert len(out) == len(df) and out["toban"].notna().all()
    return out


def cmd_feat() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = connect()
    log("前回の特徴量表（今の67個）を読み込み、登録番号を付ける…")
    df = pd.read_pickle(ER.FEAT_PKL)
    df = attach_toban(con, df)
    log("履歴（成立レースの全走）を読み込み中…")
    h = load_history(con, T_END.isoformat())
    log(f"履歴 {len(h):,} 走。窓の回数を数えています…")
    cn = counts(df, h)
    course = df["course"].to_numpy(int)
    # k を学習期間の行だけで決める
    tech = pd.read_sql_query("SELECT race_id, res_technique FROM races WHERE race_date BETWEEN ? AND ?", con,
                             params=(A_START.isoformat(), T_END.isoformat())).set_index("race_id")["res_technique"]
    rows = (df["race_date"] <= A_END.isoformat()).to_numpy()
    y = targets(df["res_rank"].to_numpy(float), df["race_id"].map(tech))
    log("k を学習期間の行で選んでいます…")
    k, table = choose_k(cn, course, y, rows)
    log(f"k = {k}")
    (OUT / "k.json").write_text(json.dumps({"k": k, "loglik": table}, ensure_ascii=False, indent=1), encoding="utf-8")
    r = rates(cn, course, k)
    rel = relations(course, r)
    for c in ["tk_n"] + TK + ["tk_att"] + VT:
        df[c] = r[c].to_numpy()
    for c in NB:
        df[c] = rel[c].to_numpy()
    df.to_pickle(FEAT_PKL)
    log(f"保存 {FEAT_PKL}")
    print(df[TECH_FEATURES].describe().T[["count", "mean", "std", "min", "max"]].to_string(), flush=True)


# ---------------------------------------------------------------- リーク確認
def _started_sql():
    return "(e.res_rank IS NOT NULL OR substr(trim(IFNULL(e.res_rank_text,'')),1,1) IN ('F','L','S'))"


def _count_sql(con, where, prm, d):
    """窓 [d−365, d−1] の成立レースで、本番の進入が分かる走の回数を SQL で直接数える。"""
    lo = (date.fromisoformat(d) - timedelta(days=SF.WIN_DAYS)).isoformat()
    st = _started_sql()
    sql = (f"SELECT COUNT(*), SUM(e.res_rank=1), SUM(e.res_rank=1 AND r.res_technique='逃げ'), "
           f"SUM(e.res_rank=1 AND r.res_technique='まくり'), SUM(e.res_rank=1 AND r.res_technique='差し'), "
           f"SUM(e.res_rank=1 AND r.res_technique='まくり差し'), "
           f"SUM(IFNULL(e.res_rank,0)<>1 AND r.res_technique IN ('差し','まくり','まくり差し')), "
           f"SUM(IFNULL(e.res_rank,0)<>1), MAX(r.race_date) "
           f"FROM entries e JOIN races r USING(race_id) WHERE r.res_status='成立' AND e.res_course IS NOT NULL "
           f"AND {st} AND {where} AND r.race_date >= ? AND r.race_date < ?")
    x = con.execute(sql, prm + [lo, d]).fetchone()
    return dict(zip(VALS + ["maxd"], [v or 0 for v in x[:8]] + [x[8]]))


def cmd_check() -> None:
    lines = []

    def p(m=""):
        lines.append(m)
        print(m, flush=True)

    df = pd.read_pickle(FEAT_PKL)
    k = json.loads((OUT / "k.json").read_text(encoding="utf-8"))["k"]
    con = connect()
    rng = np.random.default_rng(11)
    p(f"# リーク確認（{datetime.now():%Y-%m-%d %H:%M}）")
    p(f"\n- k（学習期間の行だけで選んだ値）：{k}")
    p(f"- TECH_FEATURES に res_・y_ を含む名前は無い：{not [c for c in TECH_FEATURES if c.startswith(('res_', 'y_'))]}")

    # (a1) 抜き取り200艇を SQL で直接数え直し、事前の平均と k も含めて率を作り直して照合
    test_rows = np.flatnonzero((df["race_date"] >= V_START.isoformat()).to_numpy())
    train_rows = np.flatnonzero((df["race_date"] <= A_END.isoformat()).to_numpy())
    pick = np.concatenate([rng.choice(test_rows, 150, replace=False), rng.choice(train_rows, 50, replace=False)])
    bad, late, cache = 0, 0, {}
    log("(a1) 抜き取り200艇を SQL で数え直し中…")
    for i in pick:
        d, crs, tb, vc = df.at[i, "race_date"], int(df.at[i, "course"]), int(df.at[i, "toban"]), int(df.at[i, "venue_code"])
        n = _count_sql(con, "e.toban=? AND e.res_course=?", [tb, crs], d)
        if (d, crs) not in cache:
            cache[d, crs] = _count_sql(con, "e.res_course=?", [crs], d)
        pr = cache[d, crs]
        v = _count_sql(con, "r.venue_code=? AND e.res_course=?", [vc, crs], d)
        for x in (n, pr, v):
            late += int(x["maxd"] is not None and x["maxd"] >= d)
        exp = {"tk_n": n["started"]}
        for name in TK + VT:
            col = NUM[name]
            src = n if name.startswith("tk_") else v
            prior = pr[col] / pr["started"] if pr["started"] else np.nan
            val = (src[col] + prior * k[name]) / (src["started"] + k[name])
            if (name in ONLY_C1 and crs != 1) or (name in ONLY_C26 and crs == 1):
                val = np.nan
            exp[name] = val
        exp["tk_att"] = exp["tk_makuri"] + exp["tk_sashi"] + exp["tk_mz"]
        for f, e in exp.items():
            g = df.at[i, f]
            if not ((pd.isna(g) and pd.isna(e)) or (not pd.isna(g) and not pd.isna(e) and abs(g - e) < 1e-9)):
                bad += 1
                if bad <= 5:
                    p(f"  不一致の例 {df.at[i, 'race_id']} 艇{df.at[i, 'boat_no']} {f}: 特徴量={g} 数え直し={e}")
    p(f"\n## (a1) 抜き取り200艇（検証150・学習50）を SQL で窓 [D−365, D−1] だけ数え直して照合（選手×コース・全体×コース・場×コース）")
    p(f"- 不一致 {bad} 件（{len(pick) * 12} 値中）。使った過去走の最新日がレース日以降だった件数 {late}")

    # (a2) 隣の艇との組み合わせを、1レースずつのループで作り直して照合
    races = np.arange(len(df) // 6)
    bad2 = 0
    for kk in rng.choice(races, 300, replace=False):
        g = df.iloc[kk * 6:(kk + 1) * 6]
        c = g["course"].astype(int).tolist()

        def val(course, col):
            for j in range(6):
                if c[j] == course:
                    return g[col].iloc[j]
            return np.nan
        c1n, c1m = val(1, "tk_nige"), val(1, "tk_miss")
        a = [val(cc, "tk_att") for cc in (2, 3, 4)]
        a = [x for x in a if not pd.isna(x)]
        mx = max(a) if a else np.nan
        for j in range(6):
            exp = {"nb_in_beaten": val(c[j] - 1, "tk_beaten"),
                   "nb_out_att": val(c[j] + 1, "tk_makuri") + val(c[j] + 1, "tk_mz"),
                   "race_c1_nige": c1n, "race_c1_miss": c1m, "race_att_max234": mx,
                   "own_att_x_c1miss": g["tk_att"].iloc[j] * c1m}
            for f, e in exp.items():
                gv = g[f].iloc[j]
                if not ((pd.isna(gv) and pd.isna(e)) or (not pd.isna(gv) and not pd.isna(e) and abs(gv - e) < 1e-9)):
                    bad2 += 1
    p(f"\n## (a2) 抜き取り300レースの隣の艇との組み合わせを、1艇ずつのループで計算し直し → 不一致 {bad2} 件")

    # (b) 未来を消した写しで作り直し
    WORK.mkdir(parents=True, exist_ok=True)
    tmp = WORK / "truncated.db"
    log("写しをさらに複製中（未来を消すため）…")
    shutil.copyfile(DB_COPY, tmp)
    w = sqlite3.connect(tmp)
    res_e = [r[1] for r in w.execute("PRAGMA table_info(entries)") if r[1].startswith("res_")]
    res_r = [r[1] for r in w.execute("PRAGMA table_info(races)") if r[1].startswith("res_")]
    full = connect()
    h_full = load_history(full, T_END.isoformat())
    p("\n## (b) 未来を消したデータバンクで作り直し（その日より後のレースを削除し、その日のレースの res_ 列を空にする。k は同じ値）")
    for d in ["2026-11-20", "2026-06-10", "2026-01-15"]:
        before = keep_full_races(features.build(full, d, d, require_result=False))
        before = add_technique(before, h_full, k)
        w.execute("DELETE FROM entries WHERE race_id IN (SELECT race_id FROM races WHERE race_date > ?)", (d,))
        w.execute("DELETE FROM races WHERE race_date > ?", (d,))
        w.execute(f"UPDATE entries SET {', '.join(c + '=NULL' for c in res_e)} "
                  "WHERE race_id IN (SELECT race_id FROM races WHERE race_date = ?)", (d,))
        w.execute(f"UPDATE races SET {', '.join(c + '=NULL' for c in res_r)} WHERE race_date = ?", (d,))
        w.execute("DELETE FROM racer_periods WHERE available_from > ?", (d,))
        w.commit()
        after = keep_full_races(features.build(w, d, d, require_result=False))
        after = add_technique(after, load_history(w, T_END.isoformat()), k)
        mg = before.merge(after, on=["race_id", "boat_no"], suffixes=("", "_t"))
        diff = {}
        for f in TECH_FEATURES:
            a, b = mg[f].to_numpy(float), mg[f + "_t"].to_numpy(float)
            diff[f] = int((~((np.isnan(a) & np.isnan(b)) | (np.abs(a - b) < 1e-9))).sum())
        # 前回の特徴量表（本採用の検証で使う表）の値とも照合
        ref = df[df["race_date"] == d][["race_id", "boat_no"] + TECH_FEATURES]
        mr = ref.merge(after, on=["race_id", "boat_no"], suffixes=("", "_t"))
        dref = sum(int((~((np.isnan(mr[f].to_numpy(float)) & np.isnan(mr[f + "_t"].to_numpy(float))) |
                          (np.abs(mr[f].to_numpy(float) - mr[f + "_t"].to_numpy(float)) < 1e-9))).sum()) for f in TECH_FEATURES)
        p(f"- {d}：{len(mg) // 6} レース。不一致 {sum(diff.values())} 件 {'' if not any(diff.values()) else diff}"
          f"／学習に使った特徴量表（{len(mr) // 6} レース）との不一致 {dref} 件")
    w.close()
    tmp.unlink()
    (OUT / "check.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"保存 {OUT / 'check.log'}")


# ---------------------------------------------------------------- 学習（前回の run_one を、出力先と案だけ替えて使う）
def cmd_train() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for s in SEEDS:   # base は前回の結果を写す（同じ特徴量表・同じ期間・同じ手順・同じ種）
        dst = OUT / f"res_base_s{s}.pkl"
        if not dst.exists():
            shutil.copyfile(ER.OUT / f"res_base_s{s}.pkl", dst)
    ER.OUT, ER.FEAT_PKL, ER.VARIANTS = OUT, FEAT_PKL, VARIANTS
    ER.cmd_train(["tech"])


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"feat": cmd_feat, "check": cmd_check, "train": cmd_train}.get(cmd, lambda: print(__doc__))()
    return 0


if __name__ == "__main__":
    sys.exit(main())
