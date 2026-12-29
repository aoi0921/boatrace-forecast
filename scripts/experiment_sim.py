"""実験（2026-12-22）：展開シミュレーション（案C。設計 docs/design_multistage_simulation.md 7〜9章）。

共通部分：src/boatrace/simulation.py。評価は experiment_sim_eval.py、リーク確認と時間は experiment_sim_check.py。
データは前段階の写しと途中のデータ（scratchpad\\multistage、scratchpad\\st。どちらも 2026-12-14 まで）をそのまま使う。
本番の data/boatrace.db・models/ 直下・candidate・site・state は触らない。2026-12-18 以降のデータは見ない。

実行（.venv/Scripts/python.exe）：
  scripts/experiment_sim.py stdep       … ST の抜き出し方を学習期間の最後の182日で選び、直す前と後の信頼性を比べる
  scripts/experiment_sim.py fhand       … フライング・STの無い艇の扱いを学習期間の最後の182日で決める（種42）
  scripts/experiment_sim.py fiter       … 展開モデルの木の本数の割合を学習期間の最後の182日で決める（種42）
  scripts/experiment_sim.py mcn         … 抜き出す回数を学習期間の最後の182日で決める（種42）。着順まで抜き出す方法との照合（300レース）も行う
  scripts/experiment_sim.py mckl        … 回数を、実際の結果のぶれが入らない指標で決め直す
  scripts/experiment_sim.py train 42    … 展開モデル＋④⑤の学習、案C の内側と開発期間の予測、上限の参考（済みなら飛ばす）
  scripts/experiment_sim.py ctrl 42     … 対照 BF（ST を使わず、学習に使うレースだけ C とそろえた B）
出力：models/experiments/sim/
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import lightgbm as lgb  # noqa: E402
from boatrace import config, evaluation as EV, multistage as MS, simulation as SM, st_model as S, stage  # noqa: E402
import experiment_multistage as E  # noqa: E402
import experiment_st as X  # noqa: E402
import train_model as TM  # noqa: E402

WORK = Path(r"C:\Users\USER\AppData\Local\Temp\claude\s\166112368231\scratchpad\sim")
OUT = config.MODEL_DIR / "experiments" / "sim"
THREADS = 11
log = E.log
EVENTS = {"in05": "内側の隣より0.05秒以上早い", "in10": "内側の隣より0.10秒以上早い", "inslow10": "内側の隣より0.10秒以上遅い",
          "c1_05": "1コースより0.05秒以上早い", "c1_10": "1コースより0.10秒以上早い", "f": "STが0未満（フライング）"}
RULE_EVENTS = ("in05", "in10", "c1_05", "c1_10")


def save_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def load_json(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- ST の部品
class STData:
    """STモデルの予測（区切りごとに、その区切りより前だけで学習したもの）と、過去のレースの残差。"""

    def __init__(self, df: pd.DataFrame):
        n = len(df) // 6
        qq = pickle.load(open(X.Q_PKL, "rb"))
        self.blk = qq["block"][::6]
        q = qq["q"].reshape(n, 6, 3).astype(float)
        self.m, self.s = q[:, :, 1], np.maximum(q[:, :, 2] - q[:, :, 0], S.MIN_S)
        self.y = pd.read_pickle(X.TGT_PKL)["y_st"].to_numpy(float).reshape(n, 6)
        self.course = df["course"].to_numpy(int).reshape(n, 6)
        self.od = SM.position_order(self.course)
        self.wb = X.wbin_rows(df).reshape(n, 6)[:, 0]
        self.dates = df["race_date"].to_numpy()[::6]
        self.ids = df["race_id"].to_numpy()[::6]

    def donors(self, k: int, method: str) -> SM.Donors:
        """区切り k（6・7＝学習期間の最後の182日、8＝開発期間）で使うドナー。すべて区切り k の始まりより前のレース。"""
        src, _ = X.pool_source(k, self.blk, self.dates)
        start = X.BLOCKS[k] if k < X.DEV else E.V_START.isoformat()
        assert self.dates[src].max() < start, "ドナーに区切りの始まり以後のレースが入った"
        r = np.flatnonzero(src & (np.sort(self.course, 1) == np.arange(1, 7)).all(1))
        od = self.od[r]
        return SM.Donors(SM.to_pos(self.y[r], od), SM.to_pos(self.m[r], od), SM.to_pos(self.s[r], od), self.wb[r], method)


def events_of(A):
    """A (…,6) コース順のST → 出来事ごとの (…,6) の 0/1（該当しないコースは空）。"""
    out = {k: np.full(A.shape, np.nan, np.float32) for k in EVENTS}
    e = 1e-6
    d, d1 = A[..., 1:] - A[..., :-1], A[..., 1:] - A[..., :1]
    ok, ok1 = ~np.isnan(d), ~np.isnan(d1)
    for k, v, o in (("in05", d <= -0.05 + e, ok), ("in10", d <= -0.10 + e, ok), ("inslow10", d >= 0.10 - e, ok),
                    ("c1_05", d1 <= -0.05 + e, ok1), ("c1_10", d1 <= -0.10 + e, ok1)):
        out[k][..., 1:] = np.where(o, v, np.nan)
    out["f"] = np.where(np.isnan(A), np.nan, A < -e)
    return out


def st_probs(D: STData, races, method: str, k_blocks, n_draw=1024, chunk=400):
    """races（区切り k_blocks のレース）の、出来事ごとの確率 (レース,6)（コース順）。"""
    pools = pickle.load(open(X.POOL_PKL, "rb")) if method.startswith("indep") else None
    out = {k: np.full((len(races), 6), np.nan) for k in EVENTS}
    for kb in k_blocks:
        w = np.flatnonzero(D.blk[races] == kb)
        dn = None if pools else D.donors(kb, method)
        for a in range(0, len(w), chunk):
            ix = w[a:a + chunk]
            r = races[ix]
            mp, sp = SM.to_pos(D.m[r], D.od[r]), SM.to_pos(D.s[r], D.od[r])
            if pools:
                ST = SM.draw_st_indep(D.ids[r], mp, sp, D.wb[r], pools[kb], n_draw, rounding=method.endswith("round"))
                W = np.full(ST.shape[:2], 1 / n_draw)
            else:
                ST, W = SM.draw_st(D.ids[r], mp, sp, D.wb[r], dn, n_draw)
            for k, v in events_of(ST).items():
                out[k][ix] = (v * W[:, :, None]).sum(1)
    return out


def cmd_stdep() -> None:
    import experiment_st_unit as U
    D = STData(X.load_feat())
    J = {}
    for part, blocks in (("inner", (X.INNER_BLOCK, X.INNER_BLOCK + 1)), ("dev", (X.DEV,))):
        races = np.flatnonzero(np.isin(D.blk, blocks))
        act = events_of(SM.to_pos(D.y[races], D.od[races]))
        J[part] = {}
        for method in ("indep", "indep_round", "race_cz", "race_u", "race_e", "adj_cz", "adj_u", "adj_e"):
            t0 = time.time()
            pr = st_probs(D, races, method, blocks)
            res = {k: U.binary_scores(pr[k].ravel(), act[k].ravel().astype(float)) for k in EVENTS}
            for k in ("in10", "c1_10"):
                res[k]["by_course"] = {c + 1: [float(np.nanmean(pr[k][:, c][~np.isnan(act[k][:, c])])), float(np.nanmean(act[k][:, c]))]
                                       for c in range(1, 6)}
            res["rule"] = float(np.mean([res[k]["logloss"] for k in RULE_EVENTS]))
            J[part][method] = res
            log(f"{part} {method}: 対数損失の平均 {res['rule']:.5f} " + " ".join(
                f"{k} 予測{res[k]['pred']:.4f}/実際{res[k]['actual']:.4f} ECE{res[k]['ece']:.4f}" for k in EVENTS) +
                f"（{time.time() - t0:.0f}秒）")
    # 残差の似かた（学習期間の最後の182日、コース順の相関）
    r = np.flatnonzero(np.isin(D.blk, (6, 7)) & ~np.isnan(D.y).any(1))
    e = SM.to_pos(D.y[r] - D.m[r], D.od[r])
    J["corr_inner"] = np.corrcoef(e.T).tolist()
    log("残差の相関（コース順）\n" + "\n".join(" ".join(f"{v:.2f}" for v in row) for row in J["corr_inner"]))
    J["chosen"] = min(("race_cz", "race_u", "race_e", "adj_cz", "adj_u", "adj_e", "indep_round"), key=lambda m: J["inner"][m]["rule"])
    log(f"選んだ方式（学習期間の最後の182日の、4つの出来事の対数損失の平均が最小）：{J['chosen']}")
    save_json("stdep.json", J)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "stdep":
        cmd_stdep()
    elif cmd in ("fhand", "fiter", "mcn", "mckl", "train", "ctrl"):
        import experiment_sim_train as T
        getattr(T, "cmd_" + cmd)(*sys.argv[2:])
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
