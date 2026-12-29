"""実験（2026-12-18）：選手の決まり手の傾向の「少ない版」（tech_small）。

前回（experiment_technique.py、18個）の重要度（学習期間 2023-12-16〜2025-12-14 で学習したモデルの gain の割合、
種3つの平均。models/experiments/technique/report.md の 6.）だけを見て、使われていない列を外す。検証の結果は見ない。
  外す規則（先に決めた）：1着・2着・3着の3つのモデルのどれでも割合が 0.5% 未満の列。
  → tk_n・tk_mz・tk_beaten・race_c1_nige・race_c1_miss・race_att_max234・vt_mz の7個（DROP）。
  外した列は「モデルに渡さない」だけで、ほかの列の作り方（tk_att に tk_mz を含む、nb_in_beaten は tk_beaten から、
  own_att_x_c1miss は race_c1_miss から）は前回と同じ。

前回の悪化（2コースが勝つ・差しで決まったレース）の原因は、学習期間の最後の182日（設定を決める半年）だけで調べる（diag）。
  直す工夫の候補（FIX）：1コースの選手の「差されて負けた率」（1コースで出走し、1着を逃し、勝った艇の決まり手が差し）
  c1_sashied と、自分の差しの率との組み合わせ sashi_x_c1sashied ＝ tk_sashi × （1コースの艇の c1_sashied）
  （2〜6コースの行だけ）。足すかどうかは diag の結果（学習期間の半年）だけで決める。

実行（.venv/Scripts/python.exe）:
  scripts/experiment_technique_small.py feat   … FIX の列を前回の特徴量表に足して保存（k は学習期間の行で決める）
  scripts/experiment_technique_small.py diag   … 学習期間の最後の半年での原因調べ（diag.log）
  scripts/experiment_technique_small.py check  … FIX の列のリーク確認（check.log）＋外した版の列が前回と同じ値かの確認
  scripts/experiment_technique_small.py train [案…] … 案 × 種3つを学習・予測（済んだものは飛ばす）
出力: models/experiments/technique_small/
"""
import json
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
from boatrace import config, features, stage, style_form as SF  # noqa: E402
import experiment_relative as ER  # noqa: E402
import experiment_technique as ET  # noqa: E402
import retrain as R  # noqa: E402
import train_model as TM  # noqa: E402
from experiment_relative_eval import PERMS  # noqa: E402
from train_model import all_probs, keep_full_races  # noqa: E402

OUT = config.MODEL_DIR / "experiments" / "technique_small"
FEAT_PKL = OUT / "features.pkl"
WORK = Path(r"C:\Users\USER\AppData\Local\Temp\claude\s\166112368231\scratchpad\technique_small")
DROP = ["tk_n", "tk_mz", "tk_beaten", "race_c1_nige", "race_c1_miss", "race_att_max234", "vt_mz"]
SMALL = [c for c in ET.TECH_FEATURES if c not in DROP]
FIX = ["c1_sashied", "sashi_x_c1sashied"]
VARIANTS = {"base": ET.BASE, "tech": ET.BASE + ET.TECH_FEATURES, "tech_small": ET.BASE + SMALL,
            "tech_small_fix": ET.BASE + SMALL + FIX}
INNER_START = ET.A_END - timedelta(days=R.INNER_DAYS - 1)
log = ER.log


# ---------------------------------------------------------------- FIX の列
def sashied_counts(q: pd.DataFrame, h: pd.DataFrame) -> pd.DataFrame:
    """q の各行の窓 [D−365, D−1] で、1コース（本番の進入）での出走と「差されて負けた」回数（選手・全体）。"""
    h = h[h["course"] == 1].copy()
    h["sashied"] = (h["started"].astype(bool) & (h["win"] == 0) & (h["res_technique"] == "差し")).astype(int)
    h["one"] = 1
    q = q[["race_date", "toban"]].copy().reset_index(drop=True)
    q["toban"] = q["toban"].astype(int)
    q["one"] = 1
    q["race_dt"] = pd.to_datetime(q["race_date"])
    q["s365"] = q["race_dt"] - pd.Timedelta(days=SF.WIN_DAYS)
    n = SF.window(h, q, ["toban"], ["started", "sashied"])
    p = SF.window(h, q, ["one"], ["started", "sashied"])
    return pd.DataFrame({"n_st": n["started"].to_numpy(), "n_sd": n["sashied"].to_numpy(),
                         "p_st": p["started"].to_numpy(), "p_sd": p["sashied"].to_numpy()})


def fix_columns(course: np.ndarray, tk_sashi: np.ndarray, cnt: pd.DataFrame, k: int) -> pd.DataFrame:
    """6行ずつ1レース（艇番順）。c1_sashied（1コースの行だけ）と sashi_x_c1sashied（2〜6コースの行だけ）。"""
    with np.errstate(all="ignore"):
        prior = cnt["p_sd"] / cnt["p_st"].replace(0, np.nan)
        r = SF.shrink(cnt["n_sd"], cnt["n_st"], prior, k)
        r = np.where(np.isnan(prior), np.nan, r)
    r = np.where(course == 1, r, np.nan)
    n = len(course) // 6
    c = course.reshape(n, 6).astype(int)
    rv = r.reshape(n, 6)
    c1 = np.full(n, np.nan)
    for b in range(5, -1, -1):       # 1コースが2艇なら艇番の若い方（前回の relations と同じ）
        c1 = np.where(c[:, b] == 1, rv[:, b], c1)
    x = np.where(course >= 2, tk_sashi * np.repeat(c1, 6), np.nan)
    return pd.DataFrame({"c1_sashied": r, "sashi_x_c1sashied": x})


def cmd_feat() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = ET.connect()
    df = pd.read_pickle(ET.FEAT_PKL)
    log("履歴を読み込み、1コースで差されて負けた回数を数えています…")
    h = ET.load_history(con, ET.T_END.isoformat())
    cnt = sashied_counts(df, h)
    course = df["course"].to_numpy(int)
    tech = pd.read_sql_query("SELECT race_id, res_technique FROM races WHERE race_date BETWEEN ? AND ?", con,
                             params=(ET.A_START.isoformat(), ET.T_END.isoformat())).set_index("race_id")["res_technique"]
    y = ((df["res_rank"].to_numpy(float) != 1) & (df["race_id"].map(tech).to_numpy() == "差し"))
    rows = (df["race_date"] <= ET.A_END.isoformat()).to_numpy() & (course == 1)
    ll = {}
    for k in ET.K_GRID:   # k は学習期間の1コースの行だけで、対数尤度が最大の値
        r = fix_columns(course, df["tk_sashi"].to_numpy(float), cnt, k)["c1_sashied"].to_numpy()
        ok = rows & ~np.isnan(r)
        p = np.clip(r[ok], 1e-4, 1 - 1e-4)
        yy = y[ok].astype(float)
        ll[k] = float(np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p)))
    k = max(ll, key=ll.get)
    log(f"k = {k}  {ll}")
    (OUT / "k.json").write_text(json.dumps({"k": k, "loglik": ll}, indent=1), encoding="utf-8")
    fx = fix_columns(course, df["tk_sashi"].to_numpy(float), cnt, k)
    for c in FIX:
        df[c] = fx[c].to_numpy()
    df.to_pickle(FEAT_PKL)
    log(f"保存 {FEAT_PKL}")
    print(df[FIX].describe().T.to_string(), flush=True)


# ---------------------------------------------------------------- 学習期間の最後の半年での原因調べ
def inner_probs(df: pd.DataFrame, variant: str, seed: int = 42) -> dict:
    """build_settings の内側（学習期間の前1.5年で学習、最後の182日で予測）と同じ作り方。補正なしの3連単。"""
    path = WORK / f"inner_{variant}_s{seed}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    features.FEATURES = VARIANTS[variant]
    TM.PARAMS.update(seed=seed, num_threads=ER.THREADS)
    d = df["race_date"]
    tr = df[(d >= ET.A_START.isoformat()) & (d < INNER_START.isoformat())]
    va = df[(d >= INNER_START.isoformat()) & (d <= ET.A_END.isoformat())].reset_index(drop=True)
    log(f"内側 {variant}：学習 {len(tr) // 6:,} レース → 半年 {len(va) // 6:,} レース")
    m_win = TM.fit(tr, "y_win", va)
    st, _ = R.fit_stage(tr, va)
    tri = all_probs(va, m_win, None, "stage", 1, 1, stage_models=st)["sanrentan"]
    res = {"tri": tri.astype(np.float32), "iters": m_win.best_iteration}
    WORK.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(res))
    return res


def cmd_diag(variants: list[str]) -> None:
    con = ET.connect()
    df = pd.read_pickle(FEAT_PKL)
    df = df[df["race_date"] <= ET.A_END.isoformat()].reset_index(drop=True)   # 検証期間の行は読まない
    va = df[df["race_date"] >= INNER_START.isoformat()].reset_index(drop=True)
    n = len(va) // 6
    rk = va["res_rank"].to_numpy(float).reshape(n, 6)
    act = np.full((n, 3), -1)
    for k in range(3):
        hit = rk == k + 1
        act[:, k] = np.where(hit.sum(1) == 1, hit.argmax(1), -1)
    ok = (act >= 0).all(1)
    aidx = {tuple(t): i for i, t in enumerate(PERMS)}
    ai = np.array([aidx.get(tuple(x), -1) for x in act])
    crs = va["course"].to_numpy(int).reshape(n, 6)
    wc = np.where(ok, crs[np.arange(n), np.clip(act[:, 0], 0, 5)], -1)
    ids = va["race_id"].to_numpy().reshape(n, 6)[:, 0]
    tech = pd.read_sql_query("SELECT race_id, res_technique FROM races WHERE race_date BETWEEN ? AND ?", con,
                             params=(INNER_START.isoformat(), ET.A_END.isoformat())).set_index("race_id")["res_technique"]
    tech = pd.Series(ids).map(tech).fillna("不明").to_numpy()
    L = []

    def p(m=""):
        L.append(m)
        print(m, flush=True)

    loss, M1 = {}, {}
    for v in variants:
        r = inner_probs(df, v)
        tri = r["tri"].astype(float)
        loss[v] = np.where(ok, -np.log(np.clip(tri[np.arange(n), np.clip(ai, 0, 119)], 1e-9, None)), np.nan)
        M1[v] = np.stack([tri[:, PERMS[:, 0] == b].sum(1) for b in range(6)], 1)
        p(f"- {v}：1着モデルの本数 {r['iters']}、3連単の対数損失 {np.nanmean(loss[v]):.4f}")
    p(f"\n# 学習期間の最後の半年（{INNER_START}〜{ET.A_END}、{ok.sum():,} レース）での原因調べ（種42、補正なし）")
    p("\n## 1着の艇のコース・決まり手別の3連単の対数損失（各案−base）")
    p("| 区分 | レース | " + " | ".join(variants[1:]) + " |\n|---|---|" + "---|" * (len(variants) - 1))
    for name, key, vals in (("コース", wc, [1, 2, 3, 4, 5, 6]), ("決まり手", tech, ["逃げ", "まくり", "差し", "まくり差し", "抜き"])):
        for kv in vals:
            k = ok & (key == kv)
            p(f"| {name} {kv} | {k.sum():,} | " + " | ".join(f"{np.nanmean(loss[v][k] - loss['base'][k]):+.4f}" for v in variants[1:]) + " |")
    # 2コースの艇の1着の予測と実際：自分の差しの率・1コースの逃げ損ね率・1コースの差されやすさで分ける
    y1 = (np.arange(6)[None, :] == act[:, [0]]) & ok[:, None]
    c2 = (crs == 2) & ok[:, None]

    def by_q(title, x):
        p(f"\n### 2コースの艇、{title} の5分位（予測→実際（ずれ））\n| 区分 | 艇 | " + " | ".join(variants) + " |\n|---|---|" + "---|" * len(variants))
        q = np.nanquantile(x[c2], [0, .2, .4, .6, .8, 1])
        for i in range(5):
            k = c2 & (x >= q[i]) & ((x < q[i + 1]) if i < 4 else (x <= q[i + 1]))
            y = y1[k].mean()
            p(f"| 第{i + 1}（{q[i]:.3f}〜{q[i + 1]:.3f}） | {k.sum():,} | " +
              " | ".join(f"{M1[v][k].mean():.1%}→{y:.1%}（{(y - M1[v][k].mean()) * 100:+.1f}）" for v in variants) + " |")

    g = lambda c: va[c].to_numpy(float).reshape(n, 6)  # noqa: E731
    c1 = lambda c: np.repeat(np.nanmax(np.where(crs == 1, g(c), np.nan), 1, keepdims=True), 6, 1)  # noqa: E731
    with np.errstate(all="ignore"):
        by_q("自分の差しの率 tk_sashi", g("tk_sashi"))
        by_q("自分の攻めの率 tk_att", g("tk_att"))
        by_q("1コースの艇の逃げ損ね率 race_c1_miss", g("race_c1_miss"))
        by_q("1コースの艇の差されて負けた率 c1_sashied", c1("c1_sashied"))
        by_q("own_att_x_c1miss", g("own_att_x_c1miss"))
    p("\n### 進入コース別の1着確率の平均と実際\n| コース | " + " | ".join(variants) + " | 実際 |\n|---|" + "---|" * (len(variants) + 1))
    for c in range(1, 7):
        k = (crs == c) & ok[:, None]
        p(f"| {c} | " + " | ".join(f"{M1[v][k].mean():.2%}" for v in variants) + f" | {y1[k].mean():.2%} |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "diag.log").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"保存 {OUT / 'diag.log'}")


# ---------------------------------------------------------------- リーク確認
def _same(a, b) -> int:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return int((~((np.isnan(a) & np.isnan(b)) | (np.abs(a - b) < 1e-9))).sum())


def cmd_check() -> None:
    L = []

    def p(m=""):
        L.append(m)
        print(m, flush=True)

    df = pd.read_pickle(FEAT_PKL)
    old = pd.read_pickle(ET.FEAT_PKL)
    k = json.loads((OUT / "k.json").read_text(encoding="utf-8"))["k"]
    p(f"# リーク確認（{datetime.now():%Y-%m-%d %H:%M}）\n\n- FIX の k（学習期間の1コースの行だけで選んだ値）：{k}")
    p(f"- 前回の特徴量表と、tech_small に使う {len(SMALL)} 列の値の不一致：{sum(_same(df[c], old[c]) for c in SMALL)} 件"
      f"（{len(df):,} 行。行の並びの一致 {bool((df['race_id'].values == old['race_id'].values).all())}）")
    p(f"- FIX に res_・y_ の名前は無い：{not [c for c in FIX if c.startswith(('res_', 'y_'))]}")
    con = ET.connect()
    rng = np.random.default_rng(12)
    # (a1) 抜き取り：SQL で窓 [D−365, D−1] を直接数え直す（1コースの行は c1_sashied、2〜6コースの行は組み合わせ）
    test_rows = np.flatnonzero((df["race_date"] >= ET.V_START.isoformat()).to_numpy())
    train_rows = np.flatnonzero((df["race_date"] <= ET.A_END.isoformat()).to_numpy())
    races = np.concatenate([rng.choice(test_rows // 6, 150, replace=False), rng.choice(train_rows // 6, 50, replace=False)])
    st = ET._started_sql()
    bad = late = 0
    cache = {}

    def sq(where, prm, d):
        lo = (date.fromisoformat(d) - timedelta(days=SF.WIN_DAYS)).isoformat()
        x = con.execute(f"SELECT COUNT(*), SUM(IFNULL(e.res_rank,0)<>1 AND r.res_technique='差し'), MAX(r.race_date) "
                        f"FROM entries e JOIN races r USING(race_id) WHERE r.res_status='成立' AND e.res_course=1 "
                        f"AND {st} AND {where} AND r.race_date >= ? AND r.race_date < ?", prm + [lo, d]).fetchone()
        return x[0] or 0, x[1] or 0, x[2]
    log("(a1) 抜き取り200レースを SQL で数え直し中…")
    for rr in races:
        g = df.iloc[rr * 6:(rr + 1) * 6]
        d = g["race_date"].iloc[0]
        if d not in cache:
            cache[d] = sq("1=1", [], d)
        pst, psd, pm = cache[d]
        c = g["course"].astype(int).to_numpy()
        exp_r = np.full(6, np.nan)
        for j in range(6):
            if c[j] == 1:
                nst, nsd, nm = sq("e.toban=?", [int(g["toban"].iloc[j])], d)
                late += int(nm is not None and nm >= d) + int(pm is not None and pm >= d)
                exp_r[j] = (nsd + psd / pst * k) / (nst + k) if pst else np.nan
        c1v = next((exp_r[j] for j in range(6) if c[j] == 1), np.nan)
        exp_x = np.where(c >= 2, g["tk_sashi"].to_numpy(float) * c1v, np.nan)
        bad += _same(g["c1_sashied"], exp_r) + _same(g["sashi_x_c1sashied"], exp_x)
    p(f"\n## (a1) 抜き取り200レース（検証150・学習50）を SQL で窓 [D−365, D−1] だけ数え直し、1艇ずつのループで組み合わせも作り直して照合")
    p(f"- 不一致 {bad} 件（{len(races) * 12} 値中）。使った過去走の最新日がレース日以降だった件数 {late}")
    # (b) 未来を消した写しで作り直し
    WORK.mkdir(parents=True, exist_ok=True)
    tmp = WORK / "truncated.db"
    log("写しをさらに複製中…")
    shutil.copyfile(ET.DB_COPY, tmp)
    w = sqlite3.connect(tmp)
    res_e = [r[1] for r in w.execute("PRAGMA table_info(entries)") if r[1].startswith("res_")]
    res_r = [r[1] for r in w.execute("PRAGMA table_info(races)") if r[1].startswith("res_")]
    h_full = ET.load_history(con, ET.T_END.isoformat())
    kk = json.loads((ET.OUT / "k.json").read_text(encoding="utf-8"))["k"]
    p("\n## (b) 未来を消したデータバンクで作り直し（その日より後のレースを削除し、その日の res_ 列を空にする。k は同じ値）")
    for d in ["2026-11-20", "2026-06-10", "2026-01-15"]:
        def build(cn, h):
            b = keep_full_races(features.build(cn, d, d, require_result=False))
            b = ET.add_technique(b, h, kk)
            fx = fix_columns(b["course"].to_numpy(int), b["tk_sashi"].to_numpy(float), sashied_counts(b, h), k)
            for c in FIX:
                b[c] = fx[c].to_numpy()
            return b
        before = build(con, h_full)
        w.execute("DELETE FROM entries WHERE race_id IN (SELECT race_id FROM races WHERE race_date > ?)", (d,))
        w.execute("DELETE FROM races WHERE race_date > ?", (d,))
        w.execute(f"UPDATE entries SET {', '.join(c + '=NULL' for c in res_e)} "
                  "WHERE race_id IN (SELECT race_id FROM races WHERE race_date = ?)", (d,))
        w.execute(f"UPDATE races SET {', '.join(c + '=NULL' for c in res_r)} WHERE race_date = ?", (d,))
        w.execute("DELETE FROM racer_periods WHERE available_from > ?", (d,))
        w.commit()
        after = build(w, ET.load_history(w, ET.T_END.isoformat()))
        mg = before.merge(after, on=["race_id", "boat_no"], suffixes=("", "_t"))
        diff = {c: _same(mg[c], mg[c + "_t"]) for c in FIX + SMALL}
        ref = df[df["race_date"] == d][["race_id", "boat_no"] + FIX + SMALL].merge(after, on=["race_id", "boat_no"], suffixes=("", "_t"))
        dref = sum(_same(ref[c], ref[c + "_t"]) for c in FIX + SMALL)
        p(f"- {d}：{len(mg) // 6} レース。FIX・SMALL の列の不一致 {sum(diff.values())} 件"
          f"／学習に使った特徴量表（{len(ref) // 6} レース）との不一致 {dref} 件")
    w.close()
    tmp.unlink()
    (OUT / "check.log").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"保存 {OUT / 'check.log'}")


# ---------------------------------------------------------------- 学習（前回の run_one を、出力先と案だけ替えて使う）
def cmd_train(only: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for v in ("base", "tech"):   # 前回の結果を写す（同じ特徴量表の値・同じ期間・同じ手順・同じ種）
        for s in ET.SEEDS:
            dst = OUT / f"res_{v}_s{s}.pkl"
            if not dst.exists():
                shutil.copyfile(ET.OUT / f"res_{v}_s{s}.pkl", dst)
    ER.OUT, ER.FEAT_PKL, ER.VARIANTS = OUT, FEAT_PKL, VARIANTS
    ER.cmd_train(only or ["tech_small"])


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, rest = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "feat":
        cmd_feat()
    elif cmd == "diag":
        cmd_diag(rest or ["base", "tech", "tech_small", "tech_small_fix"])
    elif cmd == "check":
        cmd_check()
    elif cmd == "train":
        cmd_train(rest)
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
