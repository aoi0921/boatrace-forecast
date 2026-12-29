"""実験（2026-12-22）展開シミュレーション：データリークの確認と、1日分・1レースの予測の時間。
実行: .venv/Scripts/python.exe scripts/experiment_sim_check.py → models/experiments/sim/check.log・timing_day.json

(0) 予測の入力の列の名前に res_・y_ が無いこと。ST差の列は予測ではシミュレーションのSTだけから作ること
(a) ドナー（過去のレースの残差）・STモデル・展開モデルの学習に使った最終日が、使う期間の始まりより前であること
(b) 未来を消した写し（その日より後を削除、その日の res_ 列を空に）で、特徴量・過去の回数・STの集計・STモデル・
    シミュレーション・④⑤まで全部作り直し、保存した案C の確率と一致すること（3日）。時間もここで測る
(c) 開発期間の300レースを、着順・決まり手・本番ST・本番の進入を消した表から予測し直し、同じ確率になること
"""
import json
import pickle
import shutil
import sqlite3
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from boatrace import features, multistage as MS, simulation as SM, st_model as S  # noqa: E402
import experiment_multistage as E  # noqa: E402
import experiment_sim as M  # noqa: E402
import experiment_st as X  # noqa: E402
from experiment_st_check import load_models  # noqa: E402
from train_model import keep_full_races  # noqa: E402

DAYS = ["2026-11-20", "2026-06-10", "2026-01-15"]


class ModelC:
    """種42の案C 一式（本番に入れるとしたら、これと同じ部品が要る）。"""

    def __init__(self, n_draw, floor):
        md = M.OUT / "models_C_s42"

        def rd(n):
            return lgb.Booster(model_str=(md / f"{n}.txt").read_text(encoding="utf-8"))
        self.fast = SM.make_fast(rd("dev"), len(E.FEATS))
        self.cond = {st: rd(f"cond{st}") for st in (2, 3)}
        self.don = pickle.load(open(md / "donors.pkl", "rb"))
        self.n_draw, self.floor, self.k = n_draw, floor, E.load_k()

    def predict(self, R, ids, q, wb):
        """R：Races、q (n,6,3)：STモデルの分位点。戻り値 (pj, 3連単, 秒)。"""
        t0 = time.time()
        m, s = q[:, :, 1].astype(float), np.maximum(q[:, :, 2].astype(float) - q[:, :, 0].astype(float), S.MIN_S)
        pj = SM.simulate_joint(None, R, ids, m, s, wb, self.don, self.n_draw, floor=self.floor, fast=self.fast)
        t1 = time.time()
        p2, p3 = (MS.predict_cond(self.cond[st], R, st, self.k[f"pos{st}"]) for st in (2, 3))
        return pj, MS.trifecta(pj, p2, p3), (t1 - t0, time.time() - t1)


def wind(df):
    return S.wind_bin(pd.to_numeric(df["bi_wind_speed_m"], errors="coerce").to_numpy(float))[::6]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    L = []

    def p(m=""):
        L.append(m)
        print(m, flush=True)

    C = pickle.load(open(M.OUT / "resC_s42.pkl", "rb"))
    mc = ModelC(C["n_draw"], C["handling"]["floor"])
    p(f"# 展開シミュレーションのリーク確認（{datetime.now():%Y-%m-%d %H:%M}、種42、{C['n_draw']}回）")
    names = E.FEATS + MS.JOINT_COLS + S.ST_INPUTS + MS.COND_EXTRA[2] + MS.COND_EXTRA[3]
    p(f"\n## (0) レース前の入力の列の名前に res_・y_ が無い：{not [c for c in names if c.startswith(('res_', 'y_'))]}")
    p(f"- ST差の{len(SM.ST_COLS)}列（sv_*）は、学習では実際のST、予測ではシミュレーションのSTから作る。予測の関数 simulate_joint は本番STを引数に取らない")

    df, cn, pos = E.load_all()
    D = M.STData(df)
    p("\n## (a) 学習・ドナーの最終日が、使う期間の始まりより前か")
    p("| 使う期間 | 始まり | STモデルの学習の最終日 | ドナーの最終日 | ドナーのレース | 前か |\n|---|---|---|---|---|---|")
    fj = json.loads((X.OUT / "fitst.json").read_text(encoding="utf-8"))["blocks"]
    for k in (6, 7, 8):
        src, _ = X.pool_source(k, D.blk, D.dates)
        st0, last, dl = fj[str(k)]["start"], fj[str(k)]["train_last_date"], D.dates[src].max()
        p(f"| 区切り{k} | {st0} | {last} | {dl} | {D.donors(k, C['method']).n:,} | {'はい' if last < st0 and dl < st0 else 'いいえ'} |")
    sp = E.split(df)
    p(f"- 展開モデル・④⑤：設定用の学習は {D.dates[sp['inner_tr']].min()}〜{D.dates[sp['inner_tr']].max()}（検証 {D.dates[sp['inner_va']].min()}〜{D.dates[sp['inner_va']].max()}）、"
      f"本番用の学習は〜{D.dates[sp['train']].max()}、開発は {D.dates[sp['dev']].min()}〜{D.dates[sp['dev']].max()}。分割はレース単位（6艇は同じ側）")

    ms, vocab = load_models()
    pjC, triC = pd.Series(np.arange(len(C["ids"])), index=C["ids"]), C["tri"]
    M.WORK.mkdir(parents=True, exist_ok=True)
    tmp = M.WORK / "truncated.db"
    shutil.copyfile(E.DB_COPY, tmp)
    w = sqlite3.connect(tmp)
    res_e = [r[1] for r in w.execute("PRAGMA table_info(entries)") if r[1].startswith("res_")]
    res_r = [r[1] for r in w.execute("PRAGMA table_info(races)") if r[1].startswith("res_")]
    p(f"\n## (b) 未来を消した写しで全部作り直し（その日より後を削除し、その日の res_ 列 {len(res_e) + len(res_r)}個を空にする）")
    timing = {}
    for d in DAYS:
        w.execute("DELETE FROM payouts WHERE race_id IN (SELECT race_id FROM races WHERE race_date >= ?)", (d,))
        w.execute("DELETE FROM entries WHERE race_id IN (SELECT race_id FROM races WHERE race_date > ?)", (d,))
        w.execute("DELETE FROM races WHERE race_date > ?", (d,))
        w.execute(f"UPDATE entries SET {', '.join(c + '=NULL' for c in res_e)} WHERE race_id IN (SELECT race_id FROM races WHERE race_date = ?)", (d,))
        w.execute(f"UPDATE races SET {', '.join(c + '=NULL' for c in res_r)} WHERE race_date = ?", (d,))
        w.execute("DELETE FROM racer_periods WHERE available_from > ?", (d,))
        w.commit()
        T, t = {}, time.time()

        def lap(name):
            nonlocal t
            T[name], t = time.time() - t, time.time()
        a = keep_full_races(features.build(w, d, d, require_result=False, technique=True)).reset_index(drop=True)
        lap("features_build")
        # カテゴリの番号は、学習に使った表と同じ付け方にそろえる
        for c in E.CATS:
            a[c] = pd.Categorical(a[c].astype(str).where(a[c].notna()), categories=[str(v) for v in df[c].cat.categories])
        h = MS.load_history(w, (date.fromisoformat(d) - timedelta(days=366)).isoformat(), d)
        R = E.build_races(a, MS.player_counts(a[["race_date", "venue_code", "toban", "course"]], h), MS.PosTable(h), mc.k)
        lap("technique_history")
        hs = S.load_history(w, d)
        lap("st_history")
        Xm = S.matrix(a, S.rates(S.counts(a, hs), X.load_k()), vocab)
        q = np.sort(np.stack([m.predict(Xm) for m in ms], 1), 1).astype(np.float32).reshape(-1, 6, 3)
        lap("st_model")
        ids = a["race_id"].to_numpy()[::6]
        pj, tri, (ts, tc) = mc.predict(R, ids, q, wind(a))
        T["simulation"], T["cond"] = ts, tc
        t1 = time.time()
        one = R.subset(np.array([0]))
        mc.predict(one, ids[:1], q[:1], wind(a)[:1])
        T["one_race"] = time.time() - t1
        ix = pjC.reindex(ids)
        ok = ix.notna().to_numpy()
        j = ix[ok].astype(int).to_numpy()
        e1, e2 = np.abs(C["pj"][j] - pj[ok]).max(), np.abs(triC[j] - tri[ok]).max()
        timing[d] = {"races": len(ids), **T}
        p(f"- {d}：{ok.sum()} レースを照合。1着×決まり手の確率の差の最大 {e1:.2e}、3連単の確率の差の最大 {e2:.2e}、予測1位の不一致 {(triC[j].argmax(1) != tri[ok].argmax(1)).sum()}")
        p("  - 時間（秒）：" + "、".join(f"{k} {v:.2f}" for k, v in T.items()))
    w.close()
    tmp.unlink()

    # (c)
    dv = sp["dev"]
    pick = np.sort(np.random.default_rng(17).choice(len(dv), 300, replace=False))
    rows = E.rows_of(dv[pick])
    sub, cs = df.iloc[rows].reset_index(drop=True), cn.iloc[rows].reset_index(drop=True)
    sub["res_rank"], sub["res_technique"], sub["y_win"], sub["y_top2"] = np.nan, None, 0, 0
    qq = pickle.load(open(X.Q_PKL, "rb"))["q"][rows].reshape(-1, 6, 3)
    R = E.build_races(sub, cs, pos, mc.k)
    _, tri, _ = mc.predict(R, sub["race_id"].to_numpy()[::6], qq, wind(sub))
    p(f"\n## (c) 開発期間の300レースを、着順・決まり手を消し、本番ST・本番の進入を渡さずに予測し直し → 3連単の確率の差の最大 {np.abs(tri - triC[pick]).max():.2e}")
    up = C["tri_up"][pick]
    ok = ~np.isnan(up[:, 0])
    p(f"- 参考：同じレースで本番STを入れた値（上限の参考）との差の最大は {np.abs(up[ok] - triC[pick][ok]).max():.2f}（本番STを使っていれば0に近くなるはずの値）")
    (M.OUT / "check.log").write_text("\n".join(L) + "\n", encoding="utf-8")
    M.save_json("timing_day.json", timing)


if __name__ == "__main__":
    main()
