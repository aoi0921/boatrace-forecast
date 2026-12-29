"""実験（2026-12-26）オリジナル展示データ：開発期間の比較と記録（experiment_oriten_eval.py から呼ぶ）。

主な評価は大村を除く3場。4場計・大村だけ・場ごと・3か月ごとの結果はすべて並べる（良い所だけを選ばない）。
予測ファイル pred_{A,D}_{none,with}.pkl・pred_A_shuffle.pkl は {ids, seeds, tri (種, レース, 120)}（組の並びは combos.PERMS）。
"""
import json

import numpy as np

import experiment_oriten as O
import experiment_multistage as E
import experiment_oriten_eval as V
from boatrace import evaluation as EV, oriten
from boatrace import combos


def overlap(M, base_dev, ix):
    """展示データの各項目が、公式の展示タイムの差（とコース・A の予測）を知ったうえで1着の情報をどれだけ足すか。
    条件付きロジット（6艇の中の1着）。学習＝2024-06-16〜2025-12-14 の土台の予測つきのレース、評価＝開発期間。3場・全項目そろい。"""
    T = O.small_table("ot")
    base = [O.load(O.WORK / f"base_{a}.pkl") for a, _ in O.BLOCKS]
    lab = {r: n for n, r in enumerate(M["ids"])}

    def pack(ids, tri):
        j = np.array([lab[r] for r in ids])
        row = np.array([T["row"][r] for r in ids])
        C, order = T["C"][row], T["order"][row]
        exd = C[:, :, len(O.OT) + O.CTX.index("ex_time_diff")]
        k = np.isin(M["venue"][j], V.MAIN_V) & M["full"][j] & (order[:, 0] > 0) & ~np.isnan(exd).any(1)
        crs = C[:, :, len(O.OT)]
        lp = np.log(np.clip(O.decompose(tri)[0], 1e-9, None))
        z = {h: C[:, :, O.OT.index(f"ot_{h}_z")] for h in oriten.ITEMS}
        # 公式の展示タイムは、そのままと、1コースだけの効きを持たせる（展示データも同じ形）
        F = {"crs": np.stack([(crs == c).astype(float) for c in range(2, 7)], 2), "ex": two(exd * 10, crs), "lp": lp[:, :, None]}
        F.update({h: two(z[h], crs) for h in z})
        return {h: v[k] for h, v in F.items()}, order[k, 0] - 1, M["day"][j][k]
    two = lambda v, c: np.stack([v, v * (c == 1)], 2)  # noqa: E731
    tr = [pack(b["ids"], b["tri"]) for b in base]
    Ftr = {h: np.concatenate([t[0][h] for t in tr]) for h in tr[0][0]}
    ytr = np.concatenate([t[1] for t in tr])
    Fdv, ydv, ddv = pack(M["ids"][ix], base_dev)
    rows, L = [], {}
    items = list(oriten.ITEMS)
    sets = {"土台1：コース＋公式の展示タイム": ["crs", "ex"], "土台2：A の予測": ["lp"], "土台3：A の予測＋公式の展示タイム": ["lp", "ex"]}
    for nm, b in sets.items():
        L[nm] = nll(b, Ftr, ytr, Fdv, ydv)
        for add in [[h] for h in items] + [items]:
            x = nll(b + add, Ftr, ytr, Fdv, ydv)
            rows.append({"base": nm, "add": "・".join({"lap": "一周", "turn": "まわり足", "str": "直線"}[h] for h in add),
                         "n_train": len(ytr), "n_dev": len(ydv), "base_nll": float(L[nm].mean()), **V.paired(L[nm], x, ddv)})
    only = nll(["crs"], Ftr, ytr, Fdv, ydv)
    rows.append({"base": "参考：コースだけ", "add": "公式の展示タイム", "n_train": len(ytr), "n_dev": len(ydv),
                 "base_nll": float(only.mean()), **V.paired(only, L["土台1：コース＋公式の展示タイム"], ddv)})
    corr = {}
    exd = Fdv["ex"][:, :, 0].ravel()
    for h in items:
        corr[h] = float(np.corrcoef(exd, Fdv[h][:, :, 0].ravel())[0, 1])
    return rows, corr


def nll(cols, Ftr, ytr, Fdv, ydv, ridge=1.0):
    X, Z = (np.concatenate([F[c] for c in cols], 2) for F in (Ftr, Fdv))
    w = np.zeros(X.shape[2])
    r = np.arange(len(ytr))

    def prob(A, w):
        s = A @ w
        e = np.exp(s - s.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)
    for _ in range(30):                               # ニュートン法
        p = prob(X, w)
        mu = np.einsum("nk,nkf->nf", p, X)
        g = (X[r, ytr] - mu).sum(0) - ridge * w
        H = np.einsum("nk,nkf,nkg->fg", p, X, X) - mu.T @ mu + ridge * np.eye(len(w))
        d = np.linalg.solve(H, g)
        w += d
        if np.abs(d).max() < 1e-8:
            break
    return -np.log(prob(Z, w)[np.arange(len(ydv)), ydv])


def main() -> None:
    M = V.meta()
    sel = json.loads((O.OUT / "select.json").read_text(encoding="utf-8"))
    c = sel["main"]
    v4 = np.isin(M["venue"], oriten.VENUES)
    dv = np.flatnonzero(v4 & (M["day"] >= E.V_START.isoformat()) & (M["day"] <= E.T_END.isoformat()))
    iv = np.flatnonzero(v4 & (M["day"] >= E.INNER_START.isoformat()) & (M["day"] <= E.A_END.isoformat()))
    S = V.SEEDS
    A = {s: O.load(E.OUT / f"resA_s{s}.pkl") for s in S}
    none, none_in = ({s: V.align(M, A[s], x, q) for s in S} for x, q in ((dv, False), (iv, True)))
    get = lambda n, v, w, ss, x: {s: V.align(M, V.res(f"res{n}_{v}_{w}_s{s}"), x) for s in ss}  # noqa: E731
    P = {"A なし": (none, none_in)}
    for n in (1, 2):
        if all((O.OUT / f"res{n}_ot_full_s{s}.pkl").exists() for s in S):
            P[f"A あり（案{n}）"] = (get(n, "ot", "full", S, dv), get(n, "ot", "inner", S, iv))
    hasB = c == 2 and all((O.OUT / f"res2D_ot_full_s{s}.pkl").exists() for s in S)
    if hasB:
        for kd in ("B", "D"):
            nn = [{s: V.align(M, dict(zip(("ids", "tri"), O.base_tri(kd, s, w)[1:])), x) for s in S} for w, x in (("full", dv), ("inner", iv))]
            P[f"{kd} なし"] = tuple(nn)
            P[f"{kd} あり"] = (get("2" + kd, "ot", "full", S, dv), get("2" + kd, "ot", "inner", S, iv))
    shuf = (get(c, "x", "full", [42], dv), get(c, "x", "inner", [42], iv))
    main_nm = f"A あり（案{c}）"
    comps = [(f"A：案{n}−なし" + ("【主】" if n == c else ""), "A なし", f"A あり（案{n}）") for n in (c, 3 - c) if f"A あり（案{n}）" in P]
    if hasB:
        comps += [("D：あり−なし", "D なし", "D あり"), ("B：あり−なし", "B なし", "B あり")]
    J, L = {"select": sel, "weight_A_in_D": V.W}, []
    p = L.append
    zones = {"大村を除く3場【主】": V.MAIN_V, "4場の合計（参考）": oriten.VENUES, "大村だけ（参考）": (24,)}
    p("# 実験：オリジナル展示データ（一周・まわり足・直線）を足す効果")
    p("")
    p(f"- 期間：学習 {E.A_START}〜{E.A_END}、設定 {E.INNER_START}〜{E.A_END}、開発 {E.V_START}〜{E.T_END}。種 {S} の平均。比べ方は plan.md（学習・評価の前に記入）")
    p(f"- 主な案：案{c}（設定期間の3場の3連単の対数損失で選択。select.json）。D の重みは A {V.W}・B {1 - V.W}")
    p("- 差＝あり−なし（同じレースどうし、日単位ブートストラップの95%区間。＊＝0をまたがない）。対数損失・Brier・ECE は負が良い")
    cols = V.KEYS + ["ece", "rec"]

    def table(nm, comps, src, vs):
        lk = np.isin(M["venue"][dv], vs)
        li = np.isin(M["venue"][iv], vs)
        ix = dv[lk]
        order, days = M["order"][ix], M["day"][ix]
        y = {bt: EV.truth_index(order, bt) for bt in V.BTS}
        yi = {bt: EV.truth_index(M["order"][iv[li]], bt) for bt in V.BTS}
        keep = {}
        for lab, a, b in comps:
            cut = lambda t: ({s: x[lk] for s, x in t[0].items()}, {s: x[li] for s, x in t[1].items()})  # noqa: E731
            (na, ni), (wa, wi) = cut(src[a]), cut(src[b])
            r, prs = V.compare(na, wa, ni, wi, y, yi, order, days)
            keep[lab] = prs
            J.setdefault(nm, {})[lab] = r
            for bt, ja in V.BTS.items():
                q = r[bt]
                p(f"\n### {nm}／{lab}／{ja}（{q['n']:,}レース）")
                p("| 指標 | なし | あり | 差 [95%区間] | 種ごとの差 |\n|---|---|---|---|---|")
                for k in cols + (["first"] if "first" in q else []):
                    pc = k in V.PCT and k != "ece"
                    g = (lambda x: f"{x:.2%}") if pc else (lambda x: f"{x:.5f}" if k == "ece" else f"{x:.4f}")  # noqa: B023
                    ps = "／".join(f"{x * (100 if pc else 1):+.{2 if pc else 4}f}" for x in q[k].get("per_seed", []))
                    ex = f"（割合 {q['rec']['share_none']:.1%}→{q['rec']['share_with']:.1%}）" if k == "rec" else ""
                    p(f"| {k}{ex} | {g(q[k]['none'])} | {g(q[k]['with'])} | {V.f(q[k], k)} | {ps} |")
        return keep, y, days, ix

    src = dict(P)
    for nm, vs in zones.items():
        p(f"\n## {nm}")
        table(nm, comps, src, vs)
    # でたらめ版（種42）
    p("\n## でたらめ版（同じ場・同じ期間区分の別レースの値。種42だけ）")
    p("- この節の表の列「なし」「あり」は、見出しの「X−Y」の Y と X に読み替える（例：「でたらめ−なし」の「あり」の列＝でたらめ版）")
    one = lambda t: tuple({42: x[42]} for x in t)  # noqa: E731
    src2 = {"なし": one(P["A なし"]), "でたらめ": shuf, "あり": one(P[main_nm])}
    for nm, vs in zones.items():
        table("でたらめ版：" + nm, [("でたらめ−なし", "なし", "でたらめ"), ("あり−でたらめ", "でたらめ", "あり")], src2, vs)
    # 内訳
    y = EV.truth_index(M["order"][dv], "sanrentan")
    ok = y >= 0
    day, ven = M["day"][dv][ok], M["venue"][dv][ok]
    q = np.array([next(n for n, (a, b) in enumerate(V.QUARTERS) if a <= d <= b) for d in day])
    m3 = np.isin(ven, V.MAIN_V)
    G = [(f"場：{V.VN[v]}", ven == v) for v in oriten.VENUES]
    G += [(f"3か月：{a}〜{b}（3場）", m3 & (q == n)) for n, (a, b) in enumerate(V.QUARTERS)]
    G += [("展示データが全艇・全項目そろったレース（3場）", m3 & M["full"][dv][ok]),
          ("1コース（展示の進入）以外が勝ったレース（3場）", m3 & (M["wc"][dv][ok] != 1)), ("1コースが勝ったレース（3場）", m3 & (M["wc"][dv][ok] == 1))]
    J["groups"] = {}
    for lab, a, b in comps:
        pr = {}
        for x in (a, b):
            t = [EV.per_race(P[x][0][s], y) for s in S]
            pr[x] = {k: np.mean([z[k] for z in t], 0) for k in V.KEYS}
            pr[x]["first"] = np.mean([V.first_hit(P[x][0][s], M["order"][dv]) for s in S], 0)[ok]
        p(f"\n## 内訳（3連単）：{lab}")
        p("| 区分 | レース | 対数損失 なし | 対数損失の差 | 予測1位 なし | 予測1位の差 | 上位10組の差 | 1着の当ての差 |\n|---|---|---|---|---|---|---|---|")
        for g, mk in G:
            d = {k: V.paired(pr[a][k][mk], pr[b][k][mk], day[mk]) for k in ("logloss", "top1", "top10", "first")}
            J["groups"].setdefault(lab, {})[g] = {"n": int(mk.sum()), **d}
            p(f"| {g} | {mk.sum():,} | {pr[a]['logloss'][mk].mean():.4f} | {V.f(d['logloss'], 'logloss')} | {pr[a]['top1'][mk].mean():.2%} | "
              + " | ".join(V.f(d[k], k) for k in ("top1", "top10", "first")) + " |")
    # 公式の展示タイムとの重なり
    rows, corr = overlap(M, np.mean([none[s] for s in S], 0), dv)
    J["overlap"], J["corr_with_official"] = rows, corr
    p("\n## 公式の展示タイムとの重なり（3場、1着の条件付きロジット。学習は学習期間、数字は開発期間の1着の対数損失）")
    p(f"- 公式の展示タイム（レース平均との差）との相関：一周 {corr['lap']:.2f}、まわり足 {corr['turn']:.2f}、直線 {corr['str']:.2f}")
    p(f"- 学習 {rows[0]['n_train']:,}レース、評価 {rows[0]['n_dev']:,}レース")
    p("| 知っていること | 足すもの | 足す前の対数損失 | 差 [95%区間] |\n|---|---|---|---|")
    for r in rows:
        p(f"| {r['base']} | {r['add']} | {r['base_nll']:.4f} | {V.f(r, 'logloss')} |")
    # 寄与
    p("\n## 効いた特徴量（寄与＝gain の割合。種42。展示データの8列）")
    for n in (1, 2):
        fp = O.OUT / f"res{n}_ot_full_s42.pkl"
        if fp.exists():
            for st, im in O.load(fp)["importance"].items():
                im = im / im.sum()
                p(f"- 案{n} {st}：8列の合計 {im[O.OT].sum():.1%}。" + "、".join(f"{k} {im[k]:.1%}" for k in im[O.OT].sort_values(ascending=False).index[:8]))
    (O.OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (O.OUT / "summary.json").write_text(json.dumps(J, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    save = {"A_none": P["A なし"][0], "A_with": P[main_nm][0], "A_shuffle": shuf[0]}
    if hasB:
        save.update(D_none=P["D なし"][0], D_with=P["D あり"][0])
    for nm, t in save.items():
        O.dump({"ids": M["ids"][dv], "race_date": M["day"][dv], "venue": M["venue"][dv], "seeds": list(t),
                "tri": np.stack([t[s] for s in t]).astype(np.float32), "labels": list(combos.PERM_LABELS),
                "truth_index": y}, O.OUT / f"pred_{nm}.pkl")
    print("\n".join(L))
