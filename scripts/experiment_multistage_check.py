"""実験（2026-12-21）多段モデル：データリークの確認（scripts/experiment_multistage.py check から呼ぶ）。

(0) 特徴量の名前に res_・y_ が無いこと
(a1) 選手×コース×決まり手・場×コース・全体×コースの回数を、開発期間から抜き取った200艇について
     SQL で窓 [D−365, D−1] の走だけから数え直して照合。使った過去走の最新日がレース日より前であること
(a2) 決まり手×位置の表（2着・3着の率の分子・分母）を、抜き取った200組について SQL で数え直して照合
(b) 未来を消したデータバンク（その日より後のレースを削除し、その日の res_ 列を空に）で、
    特徴量・回数・位置の表を作り直し、元の値と一致すること（3日）
(c) 学習済みの B（種42）で、開発期間の300レースを「着順・決まり手を消した表」から予測し直し、同じ確率になること
"""
import pickle
import shutil
import sqlite3
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

import experiment_multistage as E
from boatrace import features, multistage as MS
from train_model import keep_full_races

TECH_SQL = {0: "('逃げ')", 1: "('差し')", 2: "('まくり')", 3: "('まくり差し')", 4: "('抜き','恵まれ')"}
STARTED = "(e.res_rank IS NOT NULL OR substr(trim(IFNULL(e.res_rank_text,'')),1,1) IN ('F','L','S'))"


def _counts_sql(con, where, prm, d):
    lo = (date.fromisoformat(d) - timedelta(days=365)).isoformat()
    cols = ["COUNT(*)"] + [f"SUM(e.res_rank=1 AND r.res_technique IN {TECH_SQL[t]})" for t in range(5)] + \
           [f"SUM(IFNULL(e.res_rank,0)<>1 AND r.res_technique IN {TECH_SQL[t]})" for t in range(5)] + ["MAX(r.race_date)"]
    row = con.execute(f"SELECT {', '.join(cols)} FROM entries e JOIN races r USING(race_id) "
                      f"WHERE r.res_status='成立' AND e.res_course IS NOT NULL AND {STARTED} AND {where} "
                      f"AND r.race_date >= ? AND r.race_date < ?", prm + [lo, d]).fetchone()
    return [x or 0 for x in row[:-1]], row[-1]


def run() -> None:
    lines = []

    def p(m=""):
        lines.append(m)
        print(m, flush=True)

    p(f"# 多段モデルのリーク確認（{datetime.now():%Y-%m-%d %H:%M}）")
    names = E.FEATS + MS.JOINT_COLS + MS.COND_EXTRA[2] + MS.COND_EXTRA[3]
    p(f"\n## (0) 特徴量の名前に res_・y_ が無い：{not [c for c in names if c.startswith(('res_', 'y_'))]}"
      f"（{len(E.FEATS)}列＋③{len(MS.JOINT_COLS)}列＋④⑤{len(MS.COND_EXTRA[2])}列）")
    df, cn, pos = E.load_all()
    con = E.connect()
    rng = np.random.default_rng(11)
    dev_rows = np.flatnonzero(df["race_date"].to_numpy() >= E.V_START.isoformat())
    rows = rng.choice(dev_rows, 200, replace=False)
    bad, late, cache = 0, 0, {}
    for i in rows:
        d, tb, crs, vc = df.at[i, "race_date"], int(df.at[i, "toban"]), int(df.at[i, "course"]), int(str(df.at[i, "venue_code"]))
        n, mx = _counts_sql(con, "e.toban=? AND e.res_course=?", [tb, crs], d)
        late += int(mx is not None and mx >= d)
        if (d, crs) not in cache:
            cache[d, crs] = _counts_sql(con, "e.res_course=?", [crs], d)[0]
        v, _ = _counts_sql(con, "r.venue_code=? AND e.res_course=?", [vc, crs], d)
        for pre, got in (("n", n), ("p", cache[d, crs]), ("v", v)):
            exp = np.array(got, float)
            have = cn.loc[i, [f"{pre}_{c}" for c in MS.PVALS]].to_numpy(float)
            if not np.allclose(exp, have):
                bad += 1
                if bad <= 3:
                    p(f"  不一致の例 {pre} 行{i}: SQL={exp.tolist()} 特徴量={have.tolist()}")
    p(f"\n## (a1) 選手×コース×決まり手などの回数：抜き取り200艇×3種類を SQL（窓 [D−365, D−1]）で数え直し"
      f"\n- 不一致 {bad} 件。使った過去走の最新日がレース日以降だった件数 {late}")

    # (a2) 位置の表
    n = len(df) // 6
    dates = df["race_date"].to_numpy().reshape(n, 6)[:, 0]
    venue = pd.to_numeric(df["venue_code"].astype(str)).to_numpy(int).reshape(n, 6)[:, 0]
    di = pos.day_index(dates)
    bad2 = 0
    for _ in range(200):
        r = int(rng.choice(np.flatnonzero(dates >= E.V_START.isoformat())))
        d, v = dates[r], venue[r]
        cw, c, c2 = rng.integers(1, 7), rng.integers(1, 7), rng.integers(1, 7)
        t = int(rng.choice([0, 4]) if cw == 1 else rng.integers(1, 5))
        lo = (date.fromisoformat(d) - timedelta(days=365)).isoformat()
        base = (f"FROM entries e JOIN races r USING(race_id) JOIN entries w ON w.race_id=e.race_id AND w.res_rank=1 "
                f"WHERE r.res_status='成立' AND r.race_date >= ? AND r.race_date < ? AND r.res_technique IN {TECH_SQL[t]} "
                f"AND w.res_course=? AND e.res_course=? AND IFNULL(e.res_rank,0)<>1 AND {STARTED} "
                f"AND (SELECT COUNT(*) FROM entries x WHERE x.race_id=e.race_id AND x.res_rank=1)=1")
        num, den = con.execute(f"SELECT SUM(e.res_rank=2), COUNT(*) {base}", [lo, d, int(cw), int(c)]).fetchone()
        key = pos.key2(cw - 1, t, c - 1)
        g_num, g_den = pos.p2[0].window(np.array([di[r]]), np.array([key]))[0], pos.p2[1].window(np.array([di[r]]), np.array([key]))[0]
        vn, vd = con.execute(f"SELECT SUM(e.res_rank=2), COUNT(*) {base} AND r.venue_code=?",
                             [lo, d, int(cw), int(c), int(v)]).fetchone()
        kv = np.array([(v - 1) * 180 + key])
        g_vn, g_vd = pos.p2v[0].window(np.array([di[r]]), kv)[0], pos.p2v[1].window(np.array([di[r]]), kv)[0]
        # 3着：2着の艇のコースが c2（2着が1艇に決まるレース）
        n3, d3 = con.execute(
            f"SELECT SUM(e.res_rank=3), COUNT(*) {base} AND IFNULL(e.res_rank,0)<>2 "
            f"AND (SELECT COUNT(*) FROM entries y WHERE y.race_id=e.race_id AND y.res_rank=2)=1 "
            f"AND (SELECT y.res_course FROM entries y WHERE y.race_id=e.race_id AND y.res_rank=2)=?",
            [lo, d, int(cw), int(c), int(c2)]).fetchone()
        k3 = np.array([pos.key3(cw - 1, t, c2 - 1, c - 1)])
        g_n3, g_d3 = pos.p3[0].window(np.array([di[r]]), k3)[0], pos.p3[1].window(np.array([di[r]]), k3)[0]
        exp = np.array([num or 0, den, vn or 0, vd, n3 or 0, d3], float)
        got = np.array([g_num, g_den, g_vn, g_vd, g_n3, g_d3], float)
        if not np.allclose(exp, got):
            bad2 += 1
            if bad2 <= 3:
                p(f"  不一致の例 {d} 場{v} cw{cw} t{t} c{c} c2{c2}: SQL={exp.tolist()} 表={got.tolist()}")
    p(f"\n## (a2) 決まり手×位置の表（2着・3着の分子と分母、全国と場）：抜き取り200組を SQL（窓 [D−365, D−1]）で数え直し"
      f"\n- 不一致 {bad2} 件（表は日ごとの累積で、レース日 D の値は D より前の日だけの合計）")

    # (b) 未来を消したデータバンク
    tmp = E.WORK / "truncated.db"
    E.log("写しをさらに複製中（未来を消すため）…")
    shutil.copyfile(E.DB_COPY, tmp)
    w = sqlite3.connect(tmp)
    res_e = [r[1] for r in w.execute("PRAGMA table_info(entries)") if r[1].startswith("res_")]
    res_r = [r[1] for r in w.execute("PRAGMA table_info(races)") if r[1].startswith("res_")]
    p("\n## (b) 未来を消したデータバンクで作り直し（その日より後のレースを削除し、その日の res_ 列を空にする）")
    k = E.load_k()
    for d in ["2026-11-20", "2026-06-10", "2026-01-15"]:
        w.execute("DELETE FROM payouts WHERE race_id IN (SELECT race_id FROM races WHERE race_date >= ?)", (d,))
        w.execute("DELETE FROM entries WHERE race_id IN (SELECT race_id FROM races WHERE race_date > ?)", (d,))
        w.execute("DELETE FROM races WHERE race_date > ?", (d,))
        w.execute(f"UPDATE entries SET {', '.join(c + '=NULL' for c in res_e)} "
                  "WHERE race_id IN (SELECT race_id FROM races WHERE race_date = ?)", (d,))
        w.execute(f"UPDATE races SET {', '.join(c + '=NULL' for c in res_r)} WHERE race_date = ?", (d,))
        w.execute("DELETE FROM racer_periods WHERE available_from > ?", (d,))
        w.commit()
        after = keep_full_races(features.build(w, d, d, require_result=False, technique=True))
        h = MS.load_history(w, "0000-00-00", d)
        cn_t = MS.player_counts(after[["race_date", "venue_code", "toban", "course"]], h)
        pos_t = MS.PosTable(h)
        before = df[df["race_date"] == d]
        key = ["race_id", "boat_no"]
        a = after.reset_index(drop=True).assign(_j=np.arange(len(after)))
        b = before.reset_index().rename(columns={"index": "_i"})
        mg = b[key + ["_i"]].merge(a[key + ["_j"]], on=key)
        mg = mg.sort_values("_i")
        diff = {}
        for f in E.FEATS:
            x = pd.to_numeric(df.loc[mg["_i"], f].astype(str) if isinstance(df[f].dtype, pd.CategoricalDtype) else df.loc[mg["_i"], f], errors="coerce").to_numpy(float)
            y = pd.to_numeric(after.loc[mg["_j"], f].astype(str) if isinstance(after[f].dtype, pd.CategoricalDtype) else after.loc[mg["_j"], f], errors="coerce").to_numpy(float)
            diff[f] = int((~((np.isnan(x) & np.isnan(y)) | (np.abs(x - y) < 1e-4 * np.maximum(1, np.abs(x))))).sum())
        cdiff = int((~np.isclose(cn.loc[mg["_i"]].to_numpy(float), cn_t.loc[mg["_j"]].to_numpy(float))).sum())
        # 位置の表：その日のレースの全ての (cw, t, c) と (cw, t, c2, c) を両方の表で引く
        dd = np.full(1, pos.day_index([d])[0])
        dt = np.full(1, pos_t.day_index([d])[0])
        pdiff = 0
        for v in sorted(set(pd.to_numeric(before["venue_code"].astype(str)).astype(int))):
            for cw in range(1, 7):
                for t in range(5):
                    for c in range(1, 7):
                        a1 = pos.pos2(dd, np.array([v]), np.array([cw]), np.array([t]), np.array([c]), k["pos2"])
                        a2 = pos_t.pos2(dt, np.array([v]), np.array([cw]), np.array([t]), np.array([c]), k["pos2"])
                        for c2 in range(1, 7):
                            b1 = pos.pos3(dd, np.array([v]), np.array([cw]), np.array([t]), np.array([c2]), np.array([c]), k["pos3"])
                            b2 = pos_t.pos3(dt, np.array([v]), np.array([cw]), np.array([t]), np.array([c2]), np.array([c]), k["pos3"])
                            for x, y in zip(b1, b2):
                                pdiff += int(not np.allclose(x, y, equal_nan=True))
                        for x, y in zip(a1, a2):
                            pdiff += int(not np.allclose(x, y, equal_nan=True))
        p(f"- {d}：{len(mg) // 6} レース。不一致 特徴量 {sum(diff.values())} 件・選手などの回数 {cdiff} 件・位置の表 {pdiff} 件"
          f"{'' if not any(diff.values()) else ' ' + str({k_: v_ for k_, v_ in diff.items() if v_})}")
    w.close()
    tmp.unlink()

    # (c) 予測が実際の着順・決まり手を使わないこと
    pth = E.OUT / "models_B_s42"
    if pth.exists():
        import lightgbm as lgb
        models = {n: lgb.Booster(model_str=(pth / f"{n}.txt").read_text(encoding="utf-8")) for n in ("joint", "cond2", "cond3")}
        sp = E.split(df)
        pick = np.sort(rng.choice(sp["dev"], 300, replace=False))
        sub = df.iloc[E.rows_of(pick)].reset_index(drop=True)
        cs = cn.iloc[E.rows_of(pick)].reset_index(drop=True)
        R1 = E.build_races(sub, cs, pos, k)
        sub2 = sub.copy()
        sub2["res_rank"] = np.nan
        sub2["res_technique"] = None
        sub2["y_win"] = 0
        R2 = E.build_races(sub2, cs, pos, k)
        t1, t2 = E.predict_B(models, R1, k)[2], E.predict_B(models, R2, k)[2]
        p(f"\n## (c) 開発期間の300レースを、着順・決まり手を消した表から予測し直し → 3連単の確率の最大の差 {np.abs(t1 - t2).max():.2e}")
    else:
        p("\n## (c) B の学習前のため省略")
    (E.OUT / "check.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    E.log(f"保存 {E.OUT / 'check.log'}")
