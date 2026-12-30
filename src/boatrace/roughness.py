"""荒れ度（CLAUDE.md「荒れ度」）。今の3連単の予測は変えず、予測がどのくらい当てになるレースかを示す。

- 上位10組に正解が入らない確率などは、サイト用データの3連単の確率から画面側（site/are.js）が計算する（係数は site/are.json）
- 「1コースが逃げない確率」だけはモデルが要るため、ここで計算して site/are/<日付>.json に書く
使う値はすべてレース前に分かるもの。過去の成績は前日までの結果だけを数える。
"""
import json
import re

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config

MODEL_DIR = config.MODEL_DIR / "roughness"
OUT_DIR = config.SITE_DIR / "are"
D0 = pd.Timestamp("2023-01-01")
PERMS = np.array([(a, b, c) for a in range(6) for b in range(6) for c in range(6) if len({a, b, c}) == 3])

# 艇ごと（コース順に並べる）の材料と、理由をまとめるときの名前
BOAT = {"class_rank": "級別", "nat_win_rate": "全国勝率", "loc_win_rate": "当地勝率", "motor_2rate": "モーター2連対率",
        "m3": "モーター3連対率（90日）", "mw": "モーター1着率（90日）", "ex_time_diff": "展示タイム", "bi_exhibit_st": "展示ST",
        "bi_tilt": "チルト", "p_win_rate": "1着率", "pc_firsts_rate": "コース別1着率", "pc_top2_rate": "コース別2連対率",
        "pc3": "コース別3連対率", "p_avg_st": "平均ST", "stsd": "STのばらつき", "f30_top2_rate": "直近30日の2連対率",
        "f10_top2_rate": "直近10走の2連対率", "f30_avg_st": "直近30日の平均ST", "meet_avg_rank": "今節の平均着順",
        "f180_flying": "F率", "tk_nige": "逃げ率", "tk_miss": "逃げ損ない率", "tk_makuri": "まくり率", "tk_sashi": "差し率",
        "tk_mz": "まくり差し率", "weight_kg": "体重"}
RACE = {"venue_code": "場", "race_no": "レース番号", "distance_m": "距離", "meet_day": "何日目", "is_final_day": "最終日",
        "grade": "グレード", "race_type": "レースの種別", "bi_weather": "天候", "bi_wind_dir": "風向", "bi_wind_speed_m": "風速",
        "bi_wave_cm": "波高", "bi_air_temp_c": "気温", "race_c1_nige": "1コースの逃げ率", "race_c1_miss": "1コースの逃げ損ない率",
        "race_att_max234": "2〜4コースの攻め"}
CATS = ("venue_code", "grade", "race_type", "bi_weather", "bi_wind_dir")
CAT_IDX = [list(RACE).index(c) for c in CATS]
SHAPES = ("{}：1コースと他の平均の差", "{}の艇間のばらつき", "{}：1コースと他の最高の差", "{}：1コースと他の最低の差")
NAMES = (list(RACE.values()) + ["月", "進入の変化"] + [f"{c}コースの{b}" for c in range(1, 7) for b in BOAT.values()]
         + [t.format(b) for t in SHAPES for b in BOAT.values()])
FAMILY = [re.sub(r"^\dコースの", "", re.sub(r"(の艇間のばらつき|：1コースと他の.*)$", "", n)) for n in NAMES]
MIN_PUSH = 0.05   # これ未満の寄与は理由にしない
N_REASONS = 3


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _history(con, f: pd.DataFrame) -> pd.DataFrame:
    """f の各レースの前日までの結果。1日分の予測では、その日に走る選手・モーターの分だけを読む。"""
    first, last = pd.to_datetime(f["race_date"]).min(), pd.to_datetime(f["race_date"]).max()
    span = ((first - pd.Timedelta(days=366)).strftime("%Y-%m-%d"), last.strftime("%Y-%m-%d"))
    h = pd.read_sql_query(
        "SELECT r.race_date d, r.venue_code v, e.toban, e.motor_no m, e.res_course c, e.res_rank k, e.res_st st "
        "FROM races r JOIN entries e USING(race_id) WHERE r.race_date BETWEEN ? AND ? AND r.res_status='成立' "
        "AND e.res_course IS NOT NULL", con, params=span)
    h["d"] = (pd.to_datetime(h["d"]) - D0).dt.days
    st = h["st"].where(h["st"].between(0, .6))
    return h.assign(n=1, t3=(h["k"] <= 3) * 1, w=(h["k"] == 1) * 1, sn=st.notna() * 1, s1=st.fillna(0), s2=st.fillna(0) ** 2)


def _window(h, f, keys, vals, days):
    """キーごとの [前日−days+1, 前日] の合計（当日の結果は数えない）。"""
    g = (h.dropna(subset=keys).groupby(keys + ["d"])[vals].sum().sort_index()
         .groupby(level=list(range(len(keys)))).cumsum().reset_index().sort_values("d"))
    g[keys] = g[keys].astype(np.int64)
    q = f[keys + ["d"]].fillna(-1).astype(np.int64)
    q["i"] = np.arange(len(q))
    a, b = (pd.merge_asof(q.assign(d=q["d"] - s).sort_values("d"), g, on="d", by=keys).sort_values("i")[vals]
            .fillna(0).to_numpy() for s in (1, days + 1))
    return pd.DataFrame(a - b, columns=vals)


def matrix(con, df: pd.DataFrame, cats: dict) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """features.build(technique=True) の表 → (race_id, 特徴 X, コース順の艇の並び, 艇ごとの値 [レース,コース,項目])。"""
    f = df.sort_values(["race_id", "boat_no"]).reset_index(drop=True)
    ids = f["race_id"].astype(str).tolist()[::6]
    n = len(ids)
    motor = pd.read_sql_query("SELECT e.race_id, e.boat_no, e.motor_no FROM races r JOIN entries e USING(race_id) WHERE r.race_date "
                              "BETWEEN ? AND ?", con, params=(min(f["race_date"]), max(f["race_date"])))
    motor = motor.set_index(["race_id", "boat_no"])["motor_no"]
    f = f.assign(m=pd.to_numeric(motor.reindex(pd.MultiIndex.from_arrays([f["race_id"], f["boat_no"]])), errors="coerce").to_numpy(),
                 d=(pd.to_datetime(f["race_date"]) - D0).dt.days, v=f["race_id"].str[9:11].astype(int), c=f["course"])
    h = _history(con, f)
    a = _window(h, f, ["toban", "c"], ["n", "t3"], 365)
    f["pc3"] = np.where(a["n"] >= 10, a["t3"] / a["n"].clip(lower=1), np.nan)
    a = _window(h, f, ["toban"], ["sn", "s1", "s2"], 365)
    sn = a["sn"].clip(lower=1)
    f["stsd"] = np.where(a["sn"] >= 20, np.sqrt(np.maximum(a["s2"] / sn - (a["s1"] / sn) ** 2, 0)), np.nan)
    a = _window(h, f, ["v", "m"], ["n", "t3", "w"], 90)
    f["m3"] = np.where(a["n"] >= 10, a["t3"] / a["n"].clip(lower=1), np.nan)
    f["mw"] = np.where(a["n"] >= 10, a["w"] / a["n"].clip(lower=1), np.nan)

    order = np.argsort(f["course"].to_numpy().reshape(n, 6) * 10 + np.arange(6), 1)
    B = np.stack([pd.to_numeric(f[c], errors="coerce").to_numpy(np.float32) for c in BOAT], 1).reshape(n, 6, -1)
    B = np.take_along_axis(B, order[:, :, None], 1)
    one = f.iloc[::6]
    R = np.full((n, len(RACE)), np.nan, np.float32)
    for j, c in enumerate(RACE):
        if c in CATS:  # 種類は、学習のときに決めた番号に合わせる（知らない種類は欠損）
            code = {v: i for i, v in enumerate(cats[c])}
            R[:, j] = [code.get(x, np.nan) if x == x and x is not None else np.nan for x in one[c].astype(object)]
        else:
            R[:, j] = pd.to_numeric(one[c], errors="coerce")
    month = pd.to_datetime(one["race_date"]).dt.month.to_numpy()[:, None]
    moved = (order != np.arange(6)).sum(1)[:, None]
    first, rest = B[:, 0], B[:, 1:]
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # 全部欠損の行の警告（欠損のまま使う）
            shape = [first - np.nanmean(rest, 1), np.nanstd(B, 1), first - np.nanmax(rest, 1), first - np.nanmin(rest, 1)]
    X = np.concatenate([R, month, moved, B.reshape(n, -1), *shape], 1).astype(np.float32)
    assert X.shape[1] == len(NAMES)
    return ids, X, order, B


def _reasons(push: dict, x: np.ndarray, b: np.ndarray, meta: dict) -> tuple[list[str], list[str]]:
    """1レースの寄与 → 逃げにくくする条件・逃げやすくする条件の文。実際の値が文のとおりのときだけ出す。"""
    v = {k: b[:, i] for i, k in enumerate(BOAT)}
    r = {k: x[i] for i, k in enumerate(RACE)}
    avg = meta["average"]

    def gap(k):  # 1コース − ほかの艇の平均
        rest = v[k][1:]
        return v[k][0] - np.nanmean(rest) if np.isfinite(rest).any() else np.nan
    venue = int(meta["cats"]["venue_code"][int(r["venue_code"])]) if np.isfinite(r["venue_code"]) else None
    vrate = meta["venue_rate"].get(str(venue), avg["rate"]) - avg["rate"]
    best = np.nanmax(v["nat_win_rate"][1:]) - v["nat_win_rate"][0]
    attack = np.nanmax(v["tk_makuri"][1:4]) - avg["makuri"] if np.isfinite(v["tk_makuri"][1:4]).any() else np.nan
    # 項目 → (値の向き。＋なら逃げにくい側, 逃げにくい文, 逃げやすい文)
    table = [
        (("進入の変化",), x[len(RACE) + 1] or np.nan, "展示で、枠番と違うコースに入った艇がいる", None),
        (("展示タイム",), gap("ex_time_diff"), "1コースの展示タイムが、ほかの艇の平均より遅い", "1コースの展示タイムが、ほかの艇の平均より速い"),
        (("波高",), 1 if r["bi_wave_cm"] >= 5 else np.nan, "波が高い（5cm以上）", None),
        (("場",), vrate, "この場は、全国の平均より逃げが決まりにくい", "この場は、全国の平均より逃げが決まりやすい"),
        (("まくり率",), attack, "2〜4コースに、まくりで勝つことの多い選手がいる", "2〜4コースに、まくりで勝つことの多い選手がいない"),
        (("全国勝率",), best, "1コースより全国勝率の高い選手がいる", "1コースの選手の全国勝率がいちばん高い"),
        (("今節の平均着順",), gap("meet_avg_rank"), "1コースの選手の今節の着順が、ほかの艇の平均より悪い", "1コースの選手の今節の着順が、ほかの艇の平均より良い"),
        (("展示ST",), gap("bi_exhibit_st"), "1コースの展示のスタートが、ほかの艇の平均より遅い", None),
        (("モーター3連対率（90日）",), -gap("m3"), "1コースのモーターの最近の成績が、ほかの艇の平均より低い", "1コースのモーターの最近の成績が、ほかの艇の平均より高い"),
        (("コース別1着率", "逃げ率", "逃げ損ない率"), avg["c1_win"] - v["pc_firsts_rate"][0], "1コースの選手は、1コースから勝つ割合が低め", "1コースの選手は、1コースから勝つ割合が高め"),
        (("直近30日の平均ST",), gap("f30_avg_st"), "1コースの選手の最近のスタートが、ほかの艇の平均より遅い", "1コースの選手の最近のスタートが、ほかの艇の平均より速い"),
    ]
    up, down = [], []
    for fams, way, bad, good in table:
        s = sum(push[k] for k in fams)
        if s >= MIN_PUSH and way > 0 and bad:
            up.append((s, bad))
        elif s <= -MIN_PUSH and way < 0 and good:
            down.append((-s, good))
    pick = lambda xs: [t for _, t in sorted(xs, key=lambda z: -z[0])[:N_REASONS]]  # noqa: E731
    return pick(up), pick(down)


def load() -> tuple[dict, lgb.Booster]:
    meta = json.loads((MODEL_DIR / "meta.json").read_text(encoding="utf-8"))
    return meta, lgb.Booster(model_str=(MODEL_DIR / "nige.txt").read_text(encoding="utf-8"))


def not_nige(meta: dict, tri: np.ndarray, order: np.ndarray, raw: np.ndarray, shown: np.ndarray | None = None) -> np.ndarray:
    """3連単の確率とモデルの値 → 1コースが逃げない確率。shown＝展示の情報が入っているか（展示前は別の係数で直す）。"""
    win = np.stack([tri[:, PERMS[:, 0] == b].sum(1) for b in range(6)], 1)
    c1 = win[np.arange(len(tri)), order[:, 0]] / win.sum(1)
    base = sigmoid(meta["base"][0] + meta["base"][1] * logit(1 - c1))
    p = sigmoid(meta["mix"][0] + meta["mix"][1] * logit(base) + meta["mix"][2] * logit(raw))
    if shown is None:
        return p
    a = meta["pre"]
    return np.where(shown, p, sigmoid(a[0] + a[1] * logit(1 - c1) + a[2] * logit(raw)))


def two_lists(tri: np.ndarray, truth: np.ndarray, out: np.ndarray, high: float, top: float) -> dict:
    """「2通りの予想」の過去の当たり具合。波の数ごとに、普通の予想（1〜10位）と荒れたときの予想（11〜20位）に正解が入った割合。"""
    hit = (tri > tri[np.arange(len(tri)), truth][:, None]).sum(1)
    res = {}
    for k, g in (("2", (out >= high) & (out < top)), ("3", out >= top)):
        res[k] = {"races": int(g.sum()), "normal": round(float((hit[g] < 10).mean()), 3),
                  "rough": round(float(((hit[g] >= 10) & (hit[g] < 20)).mean()), 3)}
    return res


def write_day(con, day: str, df: pd.DataFrame, races: list[dict], times: dict, now_hm: str) -> int:
    """その日の「1コースが逃げない確率」と理由を site/are/<日付>.json に書く。
    締切を過ぎたレースと、展示後の値がある展示前のレースは、前の値を残す（後から書き換えない）。"""
    path = OUT_DIR / f"{day}.json"
    old = json.loads(path.read_text(encoding="utf-8"))["races"] if path.exists() else {}
    meta, model = load()
    df = df[df["race_id"].isin([r["race_id"] for r in races])]
    ids, X, order, B = matrix(con, df, meta["cats"])
    by_id = {r["race_id"]: r for r in races}
    tri = np.stack([np.asarray(by_id[i]["probs"]["sanrentan"], float) for i in ids])
    p = not_nige(meta, np.where(tri.sum(1, keepdims=True) > 0, tri, 1 / 120), order, model.predict(X),
                 np.array([by_id[i]["has_exhibition"] for i in ids]))
    contrib = model.predict(X, pred_contrib=True)[:, :-1]
    fam = np.array(FAMILY)
    out = {}
    for k, i in enumerate(ids):
        r = by_id[i]
        key = f"{r['venue_code']}-{r['race_no']}"
        t = (times or {}).get((r["venue_code"], r["race_no"]))
        before = old.get(key)
        closed = bool(t and now_hm and t <= now_hm)
        if closed or (before and before["x"] and not r["has_exhibition"]):
            if before:
                out[key] = before
            continue  # 締切後に初めて計算した値は載せない（後出しにしない）
        if r["scratched"]:
            continue
        push = {name: float(contrib[k][fam == name].sum()) for name in set(FAMILY)}
        up, down = _reasons(push, X[k], B[k], meta)
        out[key] = {"p": round(float(p[k]), 4), "x": int(r["has_exhibition"]), "up": up, "down": down}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"date": day, "races": out}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return len(out)
