"""予想AIの反省ノート（段階2。仕様は docs/yoso_ai.md）。

結果が出た日ごとに、艇ごとの「予測した確率」と「実際の着順」を記録し（data/reflection_boats.csv。手元だけに置く）、
直近90日・30日で「予測と実際のずれ」を条件ごとに集計して、サイト用の site/data/reflection.json を書き出す。

- 予測の確率：サイトに公開した予測（site/data/<日付>.json）があればそれを使う。無い日（公開前の日）は、
  その日より前のデータだけで学習した本番モデル（学習期間の終わり＜その日）で計算する。どちらもレース前の予測なので、
  答えは混ざらない（学習期間内の日は記録しない）。
- 条件（コース・展示タイム順位など）は、レース前に分かる情報から作る（predict.FACT_COLS と同じ）。
- 載せるのは、十分な数（MIN_N）があり、偶然では説明しにくい差（|z|≥Z_LINE）のものだけ。
  z＝(実際の回数−予測の合計)÷√(Σp(1−p))。あわせて差が MIN_DIFF 以上のものに限る。1日・数十レースの外れには反応しない。
"""
import csv
import json
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import combos, config, features, predict

ROWS_PATH = config.DATA_DIR / "reflection_boats.csv"
OUT_PATH = config.SITE_DIR / "data" / "reflection.json"
FIELDS = ["date", "race_id", "venue", "boat", "course", "ex", "st", "nat", "motor", "form",
          "exhibition", "p_win", "p_top2", "fav", "rank", "tech"]
WINDOWS = (90, 30)  # 集計する日数（長い方を主に使う）
MIN_N = 300         # 条件ごとに必要な数（艇の数）
Z_LINE = 2.0        # これ以上のずれだけ載せる
MIN_DIFF = 0.02     # 予測と実際の差がこれ未満なら載せない（数が多いと小さな差でも z が大きくなるため）
MAX_NOTES = 8


# ---- 記録 ----
def _boat_probs(p: dict) -> tuple[np.ndarray, np.ndarray]:
    """券種→確率（LABELS 順）→ 艇ごとの1着確率・2着以内確率。"""
    win, top2 = np.zeros(6), np.zeros(6)
    for k, lab in enumerate(combos.BET_TYPES["sanrentan"][1]):
        win[int(lab[0]) - 1] += p["sanrentan"][k]
    for k, lab in enumerate(combos.BET_TYPES["nirenpuku"][1]):
        for b in lab.split("-"):
            top2[int(b) - 1] += p["nirenpuku"][k]
    return win, top2


def _results(con, start: str, end: str) -> dict[str, dict]:
    """race_id → {rank: {艇: 着順(1〜6, 失格等は0)}, tech: 決まり手}。成立したレースだけ。"""
    out: dict[str, dict] = {}
    for rid, boat, rank, tech in con.execute(
            "SELECT e.race_id, e.boat_no, e.res_rank, r.res_technique FROM entries e JOIN races r USING(race_id) "
            "WHERE r.race_date BETWEEN ? AND ? AND r.res_status='成立'", (start, end)):
        d = out.setdefault(rid, {"rank": {}, "tech": tech or ""})
        d["rank"][int(boat)] = int(rank) if rank else 0
    return out


def _published(day: str) -> dict[str, tuple[dict, bool]]:
    """サイトに公開した予測（締切時点で固定したもの）。race_id → (券種→確率, 展示の情報があったか)。"""
    path = config.SITE_DIR / "data" / f"{day}.json"
    if not path.exists():
        return {}
    pub = json.loads(path.read_text(encoding="utf-8"))
    return {f"{day.replace('-', '')}_{v['code']:02d}_{r['no']:02d}": (r["p"], bool(r["exhibition"]))
            for v in pub["venues"] for r in v["races"]}


def rows_for_range(con, start: str, end: str) -> list[dict]:
    """start〜end の艇ごとの記録。公開した予測がある日はそれを、無い日は本番モデルの予測を使う。
    本番モデルの学習期間内の日は、公開した予測が無ければ記録しない（学習に使った日は比べても意味がない）。"""
    res = _results(con, start, end)
    if not res:
        return []
    meta, boosters = predict.load_models()
    df = features.build(con, start, end, require_result=False, technique=predict.uses_technique(meta))
    ok = df.groupby("race_id")["boat_no"].transform(lambda s: sorted(s) == [1, 2, 3, 4, 5, 6])
    df = df[ok & df["race_id"].isin(res)].sort_values(["race_id", "boat_no"]).reset_index(drop=True)
    if df.empty:
        return []
    x = predict.fill_before_exhibition(df, meta)
    model_p = predict.race_probs(meta, boosters, x[meta.get("features", features.FEATURES)], x)
    pub_cache: dict[str, dict] = {}
    out = []
    for n, (rid, g) in enumerate(df.groupby("race_id", sort=True)):
        day = str(g["race_date"].iloc[0])[:10]
        if day not in pub_cache:
            pub_cache[day] = _published(day)
        if rid in pub_cache[day]:
            p, exhibited = pub_cache[day][rid]
        elif day > meta["train_range"][1]:
            p = {bt: model_p[bt][n] for bt in combos.BET_TYPES}
            exhibited = bool(g["exhibition_time"].notna().sum() >= 6)
        else:
            continue
        win, top2 = _boat_probs(p)
        fav = int(win.argmax()) + 1
        facts = predict.race_facts(g)
        for b in range(1, 7):
            f = facts[b - 1]
            out.append({"date": day, "race_id": rid, "venue": int(g["venue_code"].iloc[0]), "boat": b,
                        "course": f[0], "ex": f[1], "st": f[2], "nat": f[3], "motor": f[4], "form": f[5],
                        "exhibition": int(exhibited), "p_win": round(float(win[b - 1]), 5),
                        "p_top2": round(float(top2[b - 1]), 5), "fav": int(b == fav),
                        "rank": res[rid]["rank"].get(b, 0), "tech": res[rid]["tech"] if b == 1 else ""})
    return out


def _read() -> list[dict]:
    if not ROWS_PATH.exists():
        return []
    with ROWS_PATH.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def record_range(con, start: str, end: str) -> int:
    """start〜end の記録を作り直して保存する（その期間の古い記録は置き換える）。記録したレース数を返す。"""
    new = rows_for_range(con, start, end)
    keep = [r for r in _read() if not (start <= r["date"] <= end)]
    ROWS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ROWS_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(sorted(keep + new, key=lambda r: (r["date"], r["race_id"], int(r["boat"]))))
    return len({r["race_id"] for r in new})


# ---- 集計 ----
def _check(df: pd.DataFrame, mask, label: str, kind: str, what: str, key: str) -> dict | None:
    """条件 mask の艇について、予測の合計と実際の回数を比べる。what＝"win"（1着）か "top2"（2着以内）。"""
    g = df[mask]
    n = len(g)
    if n < MIN_N:
        return None
    p = g["p_win" if what == "win" else "p_top2"].to_numpy(float)
    y = (g["rank"].between(1, 1) if what == "win" else g["rank"].between(1, 2)).to_numpy(float)
    var = float((p * (1 - p)).sum())
    if var <= 0:
        return None
    z = (y.sum() - p.sum()) / math.sqrt(var)
    return {"key": key, "kind": kind, "label": label, "what": what, "n": n,
            "pred": float(p.mean()), "actual": float(y.mean()), "z": float(z)}


def _groups(df: pd.DataFrame) -> list[dict]:
    """調べる条件の一覧（どれも、レース前に分かる情報で決まる条件）。"""
    out = []
    ex = df["exhibition"] == 1
    for v in sorted(df["venue"].unique()):
        name = config.VENUES.get(int(v), str(v))
        out.append(_check(df, (df["venue"] == v) & (df["course"] == 1), f"{name}の1コース", "venue_in", "win", f"venue_in:{int(v)}"))
    for c in range(1, 7):
        out.append(_check(df, df["course"] == c, f"{c}コース", "course", "win", f"course:{c}"))
    for k, name in (("ex", "展示タイム"), ("st", "展示のスタート"), ("form", "直近30日の調子"), ("motor", "モーター")):
        for rk in (1, 2):
            m = (df[k] == rk) & (ex if k in ("ex", "st") else True)
            out.append(_check(df, m, f"{name}が6艇中{'1位' if rk == 1 else '2位'}の艇", k, "win", f"{k}:{rk}"))
        out.append(_check(df, (df[k] <= 2) & (df["course"] >= 4) & (ex if k in ("ex", "st") else True),
                          f"4〜6コースで、{name}が6艇中2位以内の艇", k + "_out", "top2", f"{k}_out"))
    out.append(_check(df, df["fav"] == 1, "本命の艇", "fav", "win", "fav:win"))
    out.append(_check(df, df["fav"] == 1, "本命の艇", "fav", "top2", "fav:top2"))
    return [x for x in out if x]


def _text(x: dict) -> str:
    what = "1着" if x["what"] == "win" else "2着以内"
    over = x["actual"] < x["pred"]
    unit = "レース" if x["kind"] in ("fav", "course", "venue_in") else "艇"
    return (f"{x['label']}：{what}を平均{x['pred']:.0%}と予測 → 実際は{x['actual']:.0%}（{x['n']:,}{unit}）。"
            + ("予測が高すぎました。" if over else "予測が低すぎました。"))


def _plan(x: dict) -> str:
    """ずれに対する、次の対策の見立て（段階3で、過去のデータで検証してから採り入れる候補）。"""
    over = x["actual"] < x["pred"]
    k = x["kind"]
    if k == "venue_in":
        return "この場の1コースの確率を" + ("下げた" if over else "上げた") + "予測を試します。"
    if k == "course":
        return "このコースの確率を" + ("下げた" if over else "上げた") + "予測を試します。"
    if k == "fav":
        return "本命の確率を" + ("控えめにした" if over else "高めにした") + "予測を試します。"
    name = {"ex": "展示タイム", "st": "展示のスタート", "form": "直近の調子", "motor": "モーター"}[k.replace("_out", "")]
    return f"{name}の効き方を" + ("少し弱めた" if over else "少し強めた") + "予測を試します。"


def summarize(today: date | None = None) -> dict:
    """直近の記録から反省ノートを作る。"""
    today = today or date.today()
    rows = _read()
    out = {"generated": today.isoformat(), "windows": [], "min_n": MIN_N, "z_line": Z_LINE, "min_diff": MIN_DIFF}
    if not rows:
        return out
    df = pd.DataFrame(rows)
    for c in ("venue", "boat", "exhibition", "fav", "rank"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    for c in ("course", "ex", "st", "nat", "motor", "form"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("p_win", "p_top2"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df["rank"] >= 0]
    last = df["date"].max()
    for days in WINDOWS:
        start = (date.fromisoformat(last) - timedelta(days=days - 1)).isoformat()
        w = df[df["date"] >= start]
        checked = _groups(w)
        notes = sorted((x for x in checked if abs(x["z"]) >= Z_LINE and abs(x["actual"] - x["pred"]) >= MIN_DIFF), key=lambda x: -abs(x["z"]))
        # 「4〜6コースで〇〇が上位」の条件は同じ艇が重なりやすいので、いちばん確かな1件だけ残す
        seen_out = False
        kept = []
        for x in notes:
            if x["kind"].endswith("_out"):
                if seen_out:
                    continue
                seen_out = True
            kept.append(x)
        notes = kept[:MAX_NOTES]
        for x in notes:
            x["text"] = _text(x)
            x["plan"] = _plan(x)
            x["unit"] = "レース" if x["kind"] in ("fav", "course", "venue_in") else "艇"
            x["dir"] = "over" if x["actual"] < x["pred"] else "under"
        fav = w[w["fav"] == 1]
        out["windows"].append({
            "days": days, "from": w["date"].min(), "to": w["date"].max(),
            "races": int(w["race_id"].nunique()), "checked": len(checked), "notes": notes,
            "fav_win": {"pred": float(fav["p_win"].mean()), "actual": float((fav["rank"] == 1).mean())} if len(fav) else None,
        })
    return out


def write_summary(today: date | None = None) -> dict:
    s = summarize(today)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    return s
