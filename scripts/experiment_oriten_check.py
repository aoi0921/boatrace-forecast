"""実験（2026-12-26）オリジナル展示データ：リーク確認（models/experiments/oriten/check.log）。"""
import json
import sqlite3
import sys
from datetime import datetime

import lightgbm as lgb
import numpy as np
import pandas as pd

import experiment_oriten as O
import experiment_multistage as E
from boatrace import oriten, stage

LINES = []


def p(m=""):
    LINES.append(m)
    print(m, flush=True)


def hand(con, v, d, r):
    """features_of を使わず、1レース分の8列を素朴に計算し直す。戻り値 (6×8, 使った過去の最終日)。"""
    def times(body):
        t = {k: [None] * 6 for k in "abc"}
        for ln in body.split("\n")[3:]:
            q = ln.strip("\r").split("\t")
            if len(q) == 5:
                for k, x in zip("abc", q[2:]):
                    t[k][int(q[0]) - 1] = float(x) if x.replace(".", "", 1).isdigit() else None
        return t
    past = con.execute("SELECT race_date, body FROM queue WHERE status='ok' AND venue=? AND race_date<?", (v, d)).fetchall()
    me = times(con.execute("SELECT body FROM queue WHERE venue=? AND race_date=? AND race_no=?", (v, d, r)).fetchone()[0])
    pt = [times(b) for _, b in past]
    out, zs = np.full((6, 8), np.nan), []
    for n, k in enumerate("abc"):
        mads = []
        for t in pt:
            x = [a for a in t[k] if a is not None]
            if x:
                md = np.median(x)
                mads.append(np.mean([abs(a - md) for a in x]))
        sc = np.mean(mads) if len(mads) >= oriten.MIN_PAST else np.nan
        x = [a for a in me[k] if a is not None]
        z = [np.nan] * 6
        if x:
            md = np.median(x)
            c = [min(max(a, md - oriten.CLIP * sc), md + oriten.CLIP * sc) if sc == sc else a for a in x]
            for b in range(6):
                if me[k][b] is not None:
                    a = me[k][b]
                    a = min(max(a, md - oriten.CLIP * sc), md + oriten.CLIP * sc) if sc == sc else a
                    z[b] = (a - np.mean(c)) / sc
                    out[b, 2 * n + 1] = 1 + sum(o < me[k][b] for o in x)
        out[:, 2 * n] = z
        zs.append(z)
    zs = np.array(zs, float)
    for b in range(6):
        g = zs[:, b][~np.isnan(zs[:, b])]
        out[b, 6] = g.mean() if len(g) else np.nan
    for b in range(6):
        if out[b, 6] == out[b, 6]:
            out[b, 7] = 1 + sum(o < out[b, 6] - 1e-8 for o in out[:, 6] if o == o)
    return out, max([a for a, _ in past], default="")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    O.low_priority()
    p(f"# オリジナル展示データの実験：リーク確認（{datetime.now():%Y-%m-%d %H:%M}）")
    o = O.load(O.WORK / "ot.pkl")
    meta, X = o["meta"], o["X"]
    d = meta["race_date"].to_numpy()
    p(f"\n## (0) 足した列に res_・y_ が無い：{not [c for c in O.OT + O.CTX if c.startswith(('res_', 'y_'))]}（{O.OT}、案2の文脈 {O.CTX}）")
    p(f"- 使ったレースの最終日 {d.max()}（2026-12-18 以降は読んでいない：{d.max() < '2026-12-18'}）。展示データも {o['keys']['race_date'].max()} まで")
    con = sqlite3.connect(f"file:{O.ORI_DB}?mode=ro", uri=True)
    rng = np.random.default_rng(5)
    bad = late = 0
    for i in rng.choice(np.flatnonzero(o["has"]), 200, replace=False):
        v, r = int(meta.at[i, "venue"]), int(meta.at[i, "race_no"])
        h, mx = hand(con, v, d[i], r)
        late += mx >= d[i]
        if not np.allclose(h, X[i], atol=2e-4, equal_nan=True):
            bad += 1
            if bad < 3:
                p(f"  不一致の例 場{v} {d[i]} {r}R 最大差 {np.nanmax(np.abs(h - X[i])):.5f}")
    p(f"\n## (a) 無作為の200レースを、元の本文から別のコードで計算し直し：不一致 {bad}、使った過去の最終日がレース日以降 {late}")
    p("\n## (b) レース日より後の展示データを消して作り直し")
    K = {k: n for n, k in enumerate(zip(meta["venue"], meta["race_date"], meta["race_no"]))}
    for day in ("2026-11-20", "2026-06-10", "2026-01-15", "2025-08-01"):
        keys, vals = oriten.load_raw(O.ORI_DB, day)
        F = oriten.features_of(keys, vals)
        ix = [(n, K[k]) for n, k in enumerate(zip(keys["venue"], keys["race_date"], keys["race_no"])) if k[1] == day and k in K]
        df = sum(int((~np.isclose(F[a], X[b], atol=1e-6, equal_nan=True)).sum()) for a, b in ix)
        p(f"- {day}：{len(ix)}レース、不一致 {df}")
    # 対応づけ
    con2 = E.connect()
    f = lambda s: "".join(s.split())  # noqa: E731
    miss = tot = 0
    for i in rng.choice(np.flatnonzero(o["has"]), 1000, replace=False):
        body = con.execute("SELECT body FROM queue WHERE venue=? AND race_date=? AND race_no=?",
                           (int(meta.at[i, "venue"]), d[i], int(meta.at[i, "race_no"]))).fetchone()[0]
        nm = dict(con2.execute("SELECT boat_no, racer_name FROM entries WHERE race_id=?", (meta.at[i, "race_id"],)).fetchall())
        for ln in body.splitlines()[3:]:
            q = ln.split("\t")
            a, b = f(q[1]), f(nm[int(q[0])])
            tot += 1
            miss += a[:3] != b[:3]
    p(f"\n## (c) 艇番と選手名の対応（1,000レース、番組表の名前は途中で切れるので先頭3文字で照合）：{tot}艇中の食い違い {miss}")
    part = np.where(d < E.INNER_START.isoformat(), 0, np.where(d <= E.A_END.isoformat(), 1, 2))
    row = {}
    for i in np.flatnonzero(o["has"]):
        row.setdefault((int(meta.at[i, "venue"]), part[i], X[i].tobytes()), []).append(i)
    ok = sum((int(meta.at[i, "venue"]), part[i], o["X_shuf"][i].tobytes()) in row for i in np.flatnonzero(o["has"]))
    same = sum(o["X_shuf"][i].tobytes() == X[i].tobytes() for i in np.flatnonzero(o["has"]))
    p(f"\n## (d) でたらめ版：同じ場・同じ期間区分の値から取れている {ok:,}/{int(o['has'].sum()):,}、自分自身のまま {same}")
    p("\n## (e) 案2の土台：区切りごとの学習の最終日")
    for kd, a, b in [(k_, *z) for k_ in ("base", "baseB") for z in O.BLOCKS]:
        x = O.load(O.WORK / f"{kd}_{a}.pkl")
        dd = meta.set_index("race_id").loc[x["ids"], "race_date"]
        p(f"- {'A' if kd == 'base' else 'B'} {a}〜{b}：学習の最終日 {x['train_last']}（始まりより前 {x['train_last'] < a}）、予測したレース {dd.min()}〜{dd.max()}")
    p("\n## (f) 「なし」の使い回し：前段階のファイルが同じ条件か")
    A = O.load(E.OUT / "resA_s42.pkl")
    if (O.OUT / "res1_0_inner_s42.pkl").exists():
        r0 = O.load(O.OUT / "res1_0_inner_s42.pkl")
        rr = {r: n for n, r in enumerate(A["ids_inner"])}
        t = A["tri_inner"][[rr[r] for r in r0["ids"]]]
        p(f"- 今の環境（8スレッド）で A を8列なし・種42で作り直し（設定期間の4場 {len(t):,}レース）：本数 {r0['iters']}（前段階 {A['iterations']}）、"
          f"3連単の確率の差の最大 {np.abs(t - r0['tri']).max():.2e}")
    df = O.load_df("ot")
    dv = np.flatnonzero((d >= E.V_START.isoformat()) & np.isin(meta["venue"].to_numpy(), oriten.VENUES))
    pick = np.sort(rng.choice(dv, 300, replace=False))
    s = df.iloc[E.rows_of(pick)].reset_index(drop=True)
    for c in ("res_rank", "y_win", "y_top2"):
        s[c] = np.nan
    s["res_technique"] = None
    L = lambda f_: lgb.Booster(model_str=f_.read_text(encoding="utf-8"))  # noqa: E731
    md = E.OUT / "models_A_s42"
    t = O.tri_A(L(md / "win.txt"), L(md / "stage2.txt"), L(md / "stage3.txt"), s, O.FEATS0)
    ra = {r: n for n, r in enumerate(A["ids"])}
    p(f"- 前段階の A（種42）の保存モデルで開発期間の300レースを予測し直し：resA_s42 との差の最大 {np.abs(t - A['tri'][[ra[r] for r in meta['race_id'][pick]]]).max():.2e}")
    p("\n## (g) 着順・決まり手を消した表から予測し直し（開発期間の300レース、種42）")
    if (O.OUT / "model1_win_s42.txt").exists():
        t = O.tri_A(*(L(O.OUT / f"model1_{n}_s42.txt") for n in ("win", "st2", "st3")), s, O.FEATS0 + O.OT)
        r1 = O.load(O.OUT / "res1_ot_full_s42.pkl")
        q = {r: n for n, r in enumerate(r1["ids"])}
        p(f"- 案1：差の最大 {np.abs(t - r1['tri'][[q[r] for r in meta['race_id'][pick]]]).max():.2e}")
    if (O.OUT / "model2_st1_s42.txt").exists():
        T = O.small_table("ot")
        T["order"][:] = 0
        k = pick[o["has"][pick]]
        C = T["C"][[T["row"][r] for r in meta["race_id"][k]]]
        t = O.apply2({n: L(O.OUT / f"model2_st{n}_s42.txt") for n in (1, 2, 3)}, C, A["tri"][[ra[r] for r in meta["race_id"][k]]])
        r2 = O.load(O.OUT / "res2_ot_full_s42.pkl")
        q = {r: n for n, r in enumerate(r2["ids"])}
        p(f"- 案2：差の最大 {np.abs(t - r2['tri'][[q[r] for r in meta['race_id'][k]]]).max():.2e}")
    sel = json.loads((O.OUT / "select.json").read_text(encoding="utf-8"))
    st = lambda x: datetime.fromtimestamp((O.OUT / x).stat().st_mtime)  # noqa: E731
    p(f"\n## (h) 設定選びに開発期間を使っていない\n- 主な案の選択に使った期間 {sel['period']}、レース {sel['n']:,}、場 {sel['venues']}、選んだ案 {sel['main']}")
    p(f"- select.json の保存 {st('select.json'):%H:%M:%S} は、開発期間の予測（種42）の保存 {st(f'res{sel['main']}_ot_full_s42.pkl'):%H:%M:%S} より前：{st('select.json') < st(f'res{sel['main']}_ot_full_s42.pkl')}")
    w = o["has"]
    p("\n## (i) 欠けの目印：場・期間区分ごとの展示データありの割合（学習前半・設定・開発）")
    for v in oriten.VENUES:
        m = meta["venue"].to_numpy() == v
        p(f"- 場{v}：" + "／".join(f"{w[m & (part == q)].mean():.1%}" for q in range(3)))
    (O.OUT / "check.log").write_text("\n".join(LINES) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
