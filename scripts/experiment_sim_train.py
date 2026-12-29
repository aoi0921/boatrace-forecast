"""実験（2026-12-22）展開シミュレーション：展開モデルの学習・回数決め・案C の予測（scripts/experiment_sim.py から呼ぶ）。

展開モデル：案B の③（85列＋決まり手の過去の率など7列）に、ST差の11列（simulation.ST_COLS）を足した 1着艇×決まり手 のモデル。
  学習：実際の本番ST（公式の0.01秒単位）。6艇のどれかに本番STが無いレース（欠場・出遅れなど）は学習から除く。
  予測：シミュレーションのST（いつも6艇ぶんある）。隣・1コースは学習でも予測でも展示の進入で決める。
④⑤：案B の2着・3着モデルを、同じ種・同じ手順で学習し直したもの（前段階の保存値と一致することを確かめる）。
"""
import pickle
import time

import numpy as np
import pandas as pd

import experiment_sim as M
import experiment_sim_fast as FA
import experiment_multistage as E
import experiment_st as X
import train_model as TM
from boatrace import evaluation as EV, multistage as MS, simulation as SM

log = E.log
N_LIST = (16, 32, 64, 128, 256, 512, 1024)
LL_TOL, P10_MEAN, P10_P99 = 0.0002, 0.001, 0.003     # 回数の決まり（下の cmd_mcn）


class Ctx:
    def __init__(self):
        self.k = E.load_k()
        df, cn, pos = E.load_all()
        self.sp = E.split(df)
        self.win, self.tech, self.order, _ = MS.labels(df, df["res_technique"])
        self.D = M.STData(df)
        self.R = E.build_races(df, cn, pos, self.k)
        self.ids = self.D.ids
        self.st_pos = SM.to_pos(self.D.y, self.D.od)
        self.method = M.load_json("stdep.json")["chosen"]
        self.don = {b: self.D.donors(b, self.method) for b in (6, 7, 8)}

    def params(self, seed):
        return dict(TM.PARAMS, seed=seed, num_threads=M.THREADS)


def dev_rows(C, ix, drop_f):
    """展開モデルの学習に使うレース。"""
    ok = (C.win[ix] >= 0) & (C.tech[ix] >= 0) & ~np.isnan(C.st_pos[ix]).any(1)
    if drop_f:
        ok &= ~(C.st_pos[ix] < 0).any(1)
    return ix[ok]


def fit_dev(C, idx, params, valid=None, rounds=3000, drop_f=False):
    def mat(ix):
        ix = dev_rows(C, ix, drop_f)
        A, r, b, t, sizes = SM.dev_matrix(C.R.subset(ix), C.st_pos[ix], C.D.od[ix])
        return A, MS.joint_label(r, b, t, C.win[ix], C.tech[ix]), sizes
    names, cats = SM.dev_names(E.FEATS), E.CATS + ["ms_tech"]
    A, y, sz = mat(idx)
    if valid is None:
        return MS.fit_np(A, y, names, cats, params, MS.seg_obj(sz), rounds=rounds)
    Av, yv, szv = mat(valid)
    return MS.fit_np(A, y, names, cats, params, MS.seg_obj(sz), MS.seg_eval(szv), Av, yv)


def simulate(C, model, races, n_draw, floor=None, tag=""):
    """races（区切り6・7・8）の案C の P(1着, 決まり手)。区切りごとにドナーを替える。"""
    out = np.zeros((len(races), 6, MS.NT), np.float32)
    for b in (6, 7, 8):
        w = np.flatnonzero(C.D.blk[races] == b)
        if not len(w):
            continue
        r = races[w]
        t0 = time.time()

        def prog(a, n):
            log(f"  {tag} 区切り{b} {a:,}/{n:,} レース（{time.time() - t0:.0f}秒）")
        out[w] = FA.simulate_joint(model, C.R.subset(r), C.ids[r], C.D.m[r], C.D.s[r], C.D.wb[r], C.don[b], n_draw, M.WORK,
                                   threads=M.THREADS, floor=floor, progress=prog)
    return out


def actual_joint(C, model, races):
    """上限の参考：実際の本番STを入れた P(1着, 決まり手)。STがそろわないレースは空。"""
    ok = np.flatnonzero(~np.isnan(C.st_pos[races]).any(1))
    out = np.full((len(races), 6, MS.NT), np.nan, np.float32)
    for a in range(0, len(ok), 5000):
        w = ok[a:a + 5000]
        r = races[w]
        p, q, b, t = SM.joint_given_st(model, C.R.subset(r), C.D.od[r], C.st_pos[r][:, None, :].astype(np.float32), M.THREADS)
        v = np.zeros((len(w), 6, MS.NT), np.float32)
        v[q, b, t] = p[:, 0]
        out[w] = v
    return out


def joint_nll(C, pj, races):
    ok = (C.win[races] >= 0) & (C.tech[races] >= 0)
    r = np.flatnonzero(ok)
    return -np.log(np.clip(pj[r, C.win[races][r], C.tech[races][r]], 1e-9, None))


def fit_conds(C, idx, params, valid=None, iters=None):
    return {st: E.fit_cond(C.R, C.win, C.tech, C.order, idx, st, C.k[f"pos{st}"], params, valid=valid,
                           rounds=3000 if iters is None else iters[f"cond{st}"]) for st in (2, 3)}


def cond_probs(C, ms, races):
    R = C.R.subset(races)
    return tuple(MS.predict_cond(ms[st], R, st, C.k[f"pos{st}"], threads=M.THREADS) for st in (2, 3))


# ---------------------------------------------------------------- フライングの扱い・本数の確かめ
def cmd_fhand():
    C = Ctx()
    p = C.params(42)
    va = C.sp["inner_va"][::4]
    res, n_draw = {}, 128
    info = {}
    for part in ("inner_tr", "inner_va", "train"):
        ix = C.sp[part]
        lab = (C.win[ix] >= 0) & (C.tech[ix] >= 0)
        miss = np.isnan(C.st_pos[ix]).any(1)
        info[part] = {"races": len(ix), "labelled": int(lab.sum()), "st_missing": int((lab & miss).sum()),
                      "with_f": int((lab & ~miss & (C.st_pos[ix] < 0).any(1)).sum())}
    log(f"レースの内訳 {info}")
    for name, drop_f in (("asis", False), ("dropF", True)):
        t0 = time.time()
        m = fit_dev(C, C.sp["inner_tr"], p, valid=C.sp["inner_va"], drop_f=drop_f)
        log(f"{name}：本数 {m.best_iteration}（{time.time() - t0:.0f}秒）")
        (M.WORK / f"inner_dev_{name}.txt").write_text(m.model_to_string(), encoding="utf-8")
        act = actual_joint(C, m, va)
        ok = ~np.isnan(act[:, 0, 0])
        res[f"{name}|実際のST（上限の参考）"] = float(joint_nll(C, act[ok], va[ok]).mean())
        for fl in ((None, 0.0) if name == "asis" else (0.0,)):
            t0 = time.time()
            pj = simulate(C, m, va, n_draw, floor=fl)
            key = f"{name}|{'STはそのまま' if fl is None else 'シミュレーションのSTは0以上'}"
            res[key] = float(joint_nll(C, pj, va).mean())
            log(f"{key}：1着×決まり手の対数損失 {res[key]:.5f}（{len(va):,}レース、{time.time() - t0:.0f}秒）")
    cand = {k: v for k, v in res.items() if "シミュ" in k or "そのまま" in k}
    M.save_json("fhand.json", {"nll": res, "info": info, "races": len(va), "n_draw": n_draw, "chosen": min(cand, key=cand.get)})
    log(f"{res}\n選んだ扱い：{min(cand, key=cand.get)}")


def cmd_fiter():
    """選んだ扱いのモデルで、木の本数を「シミュレーションのSTを入れたときの対数損失」で決める（実際のSTでの早めの打ち切り×割合）。"""
    C = Ctx()
    h, va = handling(), C.sp["inner_va"][::4]
    m = inner42(full=True)
    best, nll = m.num_trees(), {}
    for fr in (0.3, 0.45, 0.6, 0.75, 0.9, 1.0):
        t0 = time.time()
        v = joint_nll(C, simulate(C, _truncate(m, int(best * fr)), va, 128, h["floor"]), va)
        nll[fr] = float(v.mean())
        log(f"本数×{fr}（{int(best * fr)}本）：{nll[fr]:.5f}（{time.time() - t0:.0f}秒）")
    j = M.load_json("fhand.json")
    j.update(iter_nll=nll, iter_factor=min(nll, key=nll.get), iter_best_actual_st=best)
    M.save_json("fhand.json", j)
    log(f"本数の割合 = {j['iter_factor']}")


def _truncate(m, k):
    import lightgbm as lgb
    return lgb.Booster(model_str=m.model_to_string(num_iteration=k))


def handling():
    c = M.load_json("fhand.json")["chosen"]
    return {"drop_f": c.startswith("dropF"), "floor": None if "そのまま" in c else 0.0,
            "iter_factor": M.load_json("fhand.json").get("iter_factor", 1.0)}


def inner42(full=False):
    import lightgbm as lgb
    nm = "dropF" if handling()["drop_f"] else "asis"
    m = lgb.Booster(model_str=(M.WORK / f"inner_dev_{nm}.txt").read_text(encoding="utf-8"))
    return m if full else _truncate(m, int(m.num_trees() * handling()["iter_factor"]))


# ---------------------------------------------------------------- 回数
def all_donor_probs(C, fast, race, floor):
    """1レースについて、同じ風の区分のドナー全件を入れた P(1着, 決まり手 | ST)（行, ドナー）。"""
    dn, wb = C.don[C.D.blk[race]], C.D.wb[race]
    rr = np.array([race])
    od = C.D.od[rr]
    m, s = dn.center(SM.to_pos(C.D.m[rr], od))[0], SM.to_pos(C.D.s[rr], od)[0]
    z, c = dn.z[wb], dn.c[wb]
    ST = np.round(m + (z if dn.method == "race_e" else c[:, None] + s * z), 2).astype(np.float32)
    if floor is not None:
        ST = np.maximum(ST, floor)
    p, _, b, t = SM.joint_given_st(None, C.R.subset(rr), od, ST[None], fast=fast)
    return p, b, t, dn, wb


def one_pj(vals, b, t):
    out = np.zeros((1, 6, MS.NT))
    out[0, b, t] = vals
    return out


def cmd_mcn(n_races=500, reps=5):
    C = Ctx()
    h, fast = handling(), SM.make_fast(inner42(), len(E.FEATS))
    pick = np.sort(np.random.default_rng(3).choice(C.sp["inner_va"], n_races, replace=False))
    y = EV.truth_index(C.order[pick], "sanrentan")
    log("④⑤（内側、種42）")
    ms = fit_conds(C, C.sp["inner_tr"], C.params(42), valid=C.sp["inner_va"])
    p2, p3 = cond_probs(C, ms, pick)
    acc = {(m, N): {"ll": [], "p10": [], "p1": [], "chg": []} for m in ("層別", "単純") for N in N_LIST}
    ex_ll, full, t0, nd = [], [], time.time(), []
    for q, race in enumerate(pick):
        p, b, t, dn, wb = all_donor_probs(C, fast, race, h["floor"])
        nd.append(p.shape[1])
        e2, e3 = p2[q:q + 1], p3[q:q + 1]
        tri = MS.trifecta(one_pj(p.mean(1), b, t), e2, e3)[0]
        top10 = np.argsort(-tri)[:10]
        ex_ll.append(-np.log(max(tri[y[q]], 1e-12)) if y[q] >= 0 else np.nan)
        rng = np.random.default_rng(int(race))
        for N in N_LIST:
            idx, start, size = dn.leaves(wb, N)
            for m in ("層別", "単純"):
                for _ in range(reps):
                    if m == "層別":
                        ii = idx[start + np.minimum((rng.random(N) * size).astype(int), size - 1)]
                        v = p[:, ii] @ (size / size.sum())
                    else:
                        v = p[:, rng.integers(0, p.shape[1], N)].mean(1)
                    tr = MS.trifecta(one_pj(v, b, t), e2, e3)[0]
                    a = acc[m, N]
                    a["ll"].append(-np.log(max(tr[y[q]], 1e-12)) - ex_ll[-1])
                    a["p10"].append(np.abs(tr[top10] - tri[top10]))
                    a["p1"].append(abs(tr[top10[0]] - tri[top10[0]]))
                    a["chg"].append(tr.argmax() != top10[0])
        if q < 300:       # 着順まで抜き出す方法との照合（20,000回）
            Nf = 20000
            ii = rng.integers(0, p.shape[1], Nf)
            cnt = SM.sample_orders(p[:, ii], np.zeros(len(b), int), b, t, np.full((1, Nf), 1 / Nf), e2, e3, 1, rng)[0]
            full.append((cnt, tri, ex_ll[-1], y[q]))
        if q % 100 == 0:
            log(f"  {q}/{n_races} レース（{time.time() - t0:.0f}秒、ドナー {p.shape[1]:,}）")
    rows = {}
    for (m, N), a in acc.items():
        ll = np.array(a["ll"]).reshape(-1, reps)
        p10 = np.concatenate(a["p10"])
        rows[f"{m}|{N}"] = {"ll_diff": float(np.nanmean(ll)), "ll_diff_se": float(np.nanmean(ll, 1).std() / np.sqrt(n_races)),
                            "p10_mean": float(p10.mean()), "p10_p99": float(np.quantile(p10, 0.99)), "p10_max": float(p10.max()),
                            "p1_mean": float(np.mean(a["p1"])), "top1_change": float(np.mean(a["chg"]))}
        r = rows[f"{m}|{N}"]
        log(f"{m} N={N}: 対数損失の差 {r['ll_diff']:+.5f}（標準誤差 {r['ll_diff_se']:.5f}）、上位10組の誤差 平均 {r['p10_mean'] * 100:.3f}pt・99% "
            f"{r['p10_p99'] * 100:.3f}pt・最大 {r['p10_max'] * 100:.3f}pt、予測1位が変わる割合 {r['top1_change']:.2%}")
    ok = [N for N in N_LIST if abs(rows[f"層別|{N}"]["ll_diff"]) <= LL_TOL and rows[f"層別|{N}"]["p10_mean"] <= P10_MEAN
          and rows[f"層別|{N}"]["p10_p99"] <= P10_P99]
    chosen = min(ok) if ok else max(N_LIST)
    # 着順まで抜き出す方法：誤差÷理論の標準誤差
    cnt, tri = np.array([f[0] for f in full]), np.array([f[1] for f in full])
    se = np.sqrt(tri * (1 - tri) / 20000)
    big = tri >= 0.001
    zz = (cnt - tri)[big] / se[big]
    top = np.argsort(-tri, 1)[:, :10]
    fl = np.array([f[2] for f in full])
    fy = np.array([f[3] for f in full])
    okf = fy >= 0
    fr = {"races": len(full), "draws": 20000, "z_mean": float(zz.mean()), "z_rms": float(np.sqrt((zz ** 2).mean())),
          "z_over3": float((np.abs(zz) > 3).mean()), "cells": int(big.sum()), "sum_check": float(cnt.sum(1).mean()),
          "top10_abs_mean": float(np.abs(np.take_along_axis(cnt - tri, top, 1)).mean()),
          "top10_abs_theory": float((np.take_along_axis(se, top, 1) * np.sqrt(2 / np.pi)).mean()),
          "top1_agree": float((cnt.argmax(1) == tri.argmax(1)).mean()),
          "logloss_exact": float(fl[okf].mean()),
          "logloss_full": float(-np.log(np.maximum(cnt[np.flatnonzero(okf), fy[okf]], 0.5 / 20000)).mean())}
    log(f"着順まで抜き出す方法との照合：{fr}")
    M.save_json("mcn.json", {"results": rows, "chosen": chosen, "races": n_races, "reps": reps, "donors_mean": float(np.mean(nd)),
                             "rule": f"層別で、ドナー全件（厳密な値）との差が 対数損失 ±{LL_TOL} 以内、上位10組の誤差 平均≤{P10_MEAN * 100}pt・99%点≤{P10_P99 * 100}pt の最小",
                             "logloss_exact": float(np.nanmean(ex_ll)), "full": fr})
    log(f"回数 = {chosen}（{time.time() - t0:.0f}秒）")


def cmd_mckl(n_races=150, reps=5):
    """cmd_mcn の「対数損失の差」は実際の結果で測るため、標準誤差が許容幅より大きく判定に使えなかった。
    代わりに、厳密な確率（ドナー全件）が正しいとしたときの対数損失の増加の期待値 Σ p log(p/p_N)（KL）で測り、同じ許容幅で決め直す。"""
    C = Ctx()
    h, fast = handling(), SM.make_fast(inner42(), len(E.FEATS))
    pick = np.sort(np.random.default_rng(5).choice(C.sp["inner_va"], n_races, replace=False))
    ms = fit_conds(C, C.sp["inner_tr"], C.params(42), valid=C.sp["inner_va"])
    p2, p3 = cond_probs(C, ms, pick)
    kl = {(m, N): [] for m in ("層別", "単純") for N in N_LIST}
    for q, race in enumerate(pick):
        p, b, t, dn, wb = all_donor_probs(C, fast, race, h["floor"])
        e2, e3 = p2[q:q + 1], p3[q:q + 1]
        tri = MS.trifecta(one_pj(p.mean(1), b, t), e2, e3)[0]
        rng = np.random.default_rng(int(race))
        for N in N_LIST:
            idx, start, size = dn.leaves(wb, N)
            for _ in range(reps):
                ii = idx[start + np.minimum((rng.random(N) * size).astype(int), size - 1)]
                for m, v in (("層別", p[:, ii] @ (size / size.sum())), ("単純", p[:, rng.integers(0, p.shape[1], N)].mean(1))):
                    tr = MS.trifecta(one_pj(v, b, t), e2, e3)[0]
                    kl[m, N].append(float((tri * np.log(np.clip(tri, 1e-300, None) / np.clip(tr, 1e-300, None))).sum()))
    j = M.load_json("mcn.json")
    for (m, N), v in kl.items():
        r = j["results"][f"{m}|{N}"]
        r["kl"], r["kl_se"] = float(np.mean(v)), float(np.array(v).reshape(-1, reps).mean(1).std() / np.sqrt(n_races))
        log(f"{m} N={N}: 期待される対数損失の増加 {r['kl']:.6f}（標準誤差 {r['kl_se']:.6f}）、上位10組の誤差 平均 {r['p10_mean'] * 100:.3f}pt・99% {r['p10_p99'] * 100:.3f}pt")
    ok = [N for N in N_LIST if (lambda r: r["kl"] <= LL_TOL and r["p10_mean"] <= P10_MEAN and r["p10_p99"] <= P10_P99)(j["results"][f"層別|{N}"])]
    j.update(chosen_first_rule=j["chosen"], chosen=min(ok) if ok else max(N_LIST), races_kl=n_races,
             rule=f"層別で、期待される対数損失の増加≤{LL_TOL}、上位10組の誤差 平均≤{P10_MEAN * 100}pt・99%点≤{P10_P99 * 100}pt の最小")
    M.save_json("mcn.json", j)
    log(f"回数 = {j['chosen']}")


# ---------------------------------------------------------------- 学習と予測
def cmd_train(*seeds):
    C = None
    for seed in [int(s) for s in (seeds or ("42", "1", "2"))]:
        path = M.OUT / f"resC_s{seed}.pkl"
        if path.exists():
            log(f"C 種{seed}：済み")
            continue
        C = C or Ctx()
        run_seed(C, seed, path)


def run_seed(C, seed, path):
    h, N, p = handling(), M.load_json("mcn.json")["chosen"], C.params(seed)
    B = pickle.load(open(E.OUT / f"resB_s{seed}.pkl", "rb"))
    iv, dv = C.sp["inner_va"], C.sp["dev"]
    T, t0 = {}, time.time()

    def lap(k, t):
        T[k] = time.time() - t
        log(f"C 種{seed}：{k} {T[k]:.0f}秒")
    t = time.time()
    mi = fit_dev(C, C.sp["inner_tr"], p, valid=iv, drop_f=h["drop_f"])
    it = int(mi.best_iteration * h["iter_factor"])       # 割合は種42で決めた値を全ての種に使う
    lap(f"展開モデルの学習（内側、本数 {mi.best_iteration}→{it}）", t)
    mi = _truncate(mi, it)
    t = time.time()
    ci = fit_conds(C, C.sp["inner_tr"], p, valid=iv)
    assert {f"cond{s}": m.best_iteration for s, m in ci.items()} == {k: B["iterations"][k] for k in ("cond2", "cond3")}, "④⑤の本数がBと違う"
    lap("④⑤の学習（内側）", t)
    t = time.time()
    pji = simulate(C, mi, iv, N, h["floor"], "内側")
    q2, q3 = cond_probs(C, ci, iv)
    tri_inner = MS.trifecta(pji, q2, q3)
    lap("内側の予測", t)
    del ci, q2, q3
    t = time.time()
    mf = fit_dev(C, C.sp["train"], p, rounds=it, drop_f=h["drop_f"])
    lap("展開モデルの学習（全期間）", t)
    t = time.time()
    cf = fit_conds(C, C.sp["train"], p, iters=B["iterations"])
    lap("④⑤の学習（全期間）", t)
    t = time.time()
    pj = simulate(C, mf, dv, N, h["floor"], "開発")
    lap("開発期間のシミュレーション", t)
    t = time.time()
    p2, p3 = cond_probs(C, cf, dv)
    tri = MS.trifecta(pj, p2, p3)
    lap("開発期間の④⑤と3連単", t)
    same = {"p2": float(np.abs(p2 - B["p2"]).max()), "tri_B": float(np.abs(MS.trifecta(B["pj"], p2, p3) - B["tri"]).max())}
    log(f"C 種{seed}：B の作り直しとの差の最大 {same}")
    up = actual_joint(C, mf, dv)
    tri_up = np.full_like(tri, np.nan)
    ok = ~np.isnan(up[:, 0, 0])
    tri_up[ok] = MS.trifecta(up[ok], p2[ok], p3[ok])
    res = {"ids": C.ids[dv], "ids_inner": C.ids[iv], "tri": tri.astype(np.float32), "tri_inner": tri_inner.astype(np.float32),
           "pj": pj, "pj_inner": pji, "tri_up": tri_up.astype(np.float32), "pj_up": up, "iterations": it, "n_draw": N, "handling": h,
           "importance": pd.Series(mf.feature_importance("gain"), index=mf.feature_name()), "seconds": T,
           "total_seconds": time.time() - t0, "b_check": same, "method": C.method, "seed": seed}
    if seed == 42:
        md = M.OUT / "models_C_s42"
        md.mkdir(parents=True, exist_ok=True)
        (md / "dev.txt").write_text(mf.model_to_string(), encoding="utf-8")
        for st, m in cf.items():
            (md / f"cond{st}.txt").write_text(m.model_to_string(), encoding="utf-8")
        with open(md / "donors.pkl", "wb") as f:
            pickle.dump(C.don[8], f, protocol=4)
    with open(path, "wb") as f:
        pickle.dump(res, f, protocol=4)
    log(f"C 種{seed}：保存 {path.name}（全体 {time.time() - t0:.0f}秒）")


# ---------------------------------------------------------------- 対照（BF）
def cmd_ctrl(*seeds):
    """対照 BF：案B の③を、ST を入れずに、展開モデルと同じレース（フライング・STの無い艇のあるレースを除く）だけで学習し直したもの。
    C と B の差のうち、「学習に使うレースを変えた分」と「ST のシミュレーションの分」を分けるため。④⑤は B と同じ。"""
    C = None
    for seed in [int(s) for s in (seeds or ("42", "1", "2"))]:
        path = M.OUT / f"resBF_s{seed}.pkl"
        if path.exists():
            continue
        C = C or Ctx()
        h, p, iv, dv = handling(), C.params(seed), C.sp["inner_va"], C.sp["dev"]
        it = pickle.load(open(E.OUT / f"resB_s{seed}.pkl", "rb"))["iterations"]
        t0, out = time.time(), {}
        mi = E.fit_joint(C.R, C.win, C.tech, dev_rows(C, C.sp["inner_tr"], h["drop_f"]), p, valid=dev_rows(C, iv, h["drop_f"]))
        for part, ix, tr in (("inner", iv, "inner_tr"), ("dev", dv, "train")):
            m = mi if part == "inner" else E.fit_joint(C.R, C.win, C.tech, dev_rows(C, C.sp[tr], h["drop_f"]), p, rounds=mi.best_iteration)
            pj = MS.predict_joint(m, C.R.subset(ix), threads=M.THREADS)
            ms = fit_conds(C, C.sp[tr], p, iters=it)          # 本数は B と同じ（早めの打ち切りと同じ木になる）
            out[part] = (pj, MS.trifecta(pj, *cond_probs(C, ms, ix)).astype(np.float32))
            log(f"BF 種{seed}：{part}（{time.time() - t0:.0f}秒）")
        with open(path, "wb") as f:
            pickle.dump({"ids": C.ids[dv], "ids_inner": C.ids[iv], "tri": out["dev"][1], "tri_inner": out["inner"][1], "pj": out["dev"][0],
                         "iterations": mi.best_iteration, "total_seconds": time.time() - t0}, f, protocol=4)
        log(f"BF 種{seed}：保存（本数 {mi.best_iteration}）")
