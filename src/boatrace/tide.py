"""実験用：気象庁の推算潮位（天文潮）を読み、レースの締切時刻の潮の状態を出す（2026-12-15 大村の実験。本番未採用）。

推算潮位は前もって計算された予報値（月と太陽の動きだけで決まる）なので、日時だけで値が決まり、レースの結果は使わない。
大村湾の中には気象庁の地点がないため、湾につながる佐世保（地点記号 QD）で代わりにする。
大村は佐世保より潮が遅れる可能性があるため、lag 時間（大村の時刻 t の潮 ≈ 佐世保の時刻 t−lag の潮）でずらして使う。

ファイル形式（気象庁「潮位表掲載地点一覧表・テキストデータの説明」）：1行＝1日、固定幅。
   1〜72 文字：毎時潮位（0〜23時）3桁×24（cm、潮位表基準面から）
  73〜78 文字：年（下2桁）・月・日 各2桁
  79〜80 文字：地点記号
  81〜108 文字：満潮の時刻（時2桁＋分2桁）と潮位（3桁）×4（無いときは 9999 と 999）
 109〜136 文字：干潮の時刻と潮位×4（同上）
時刻は日本時（JST）。ファイルは年1回、手で data/tide/QD_年.txt に置く（取得は数秒間隔・ファイル単位）。
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

TIDE_DIR = config.DATA_DIR / "tide"
STATION = "QD"
NEAR_H = 1.5  # 満潮・干潮の前後この時間以内を「満潮付近」「干潮付近」とする
STATE_NAMES = {0: "満潮付近", 1: "干潮付近", 2: "上げ潮", 3: "下げ潮"}

TIDE_FEATURES = ["tide_level", "tide_rate", "tide_since_high", "tide_since_low", "tide_range_day", "tide_state"]


def parse_file(path: Path) -> tuple[pd.Series, pd.DataFrame]:
    """1年分のファイル → (毎時潮位の Series［index=日時］, 満潮・干潮の表［time, level, kind(0=満潮,1=干潮)］)。"""
    hours, events = [], []
    for line in Path(path).read_text(encoding="ascii").splitlines():
        if len(line) < 136:
            continue
        y, m, d = (int(line[72 + 2 * i:74 + 2 * i]) for i in range(3))
        day = pd.Timestamp(2000 + y, m, d)
        for h in range(24):
            hours.append((day + pd.Timedelta(hours=h), int(line[3 * h:3 * h + 3])))
        for kind, start in ((0, 80), (1, 108)):
            for k in range(4):
                s = line[start + 7 * k:start + 7 * k + 7]
                if s[:4] == "9999":
                    continue
                t = day + pd.Timedelta(hours=int(s[:2]), minutes=int(s[2:4]))
                events.append((t, int(s[4:7]), kind))
    hs = pd.Series(dict(hours)).sort_index()
    ev = pd.DataFrame(events, columns=["time", "level", "kind"]).sort_values("time").reset_index(drop=True)
    return hs, ev


def load(tide_dir: Path = TIDE_DIR) -> tuple[pd.Series, pd.DataFrame]:
    """data/tide/QD_年.txt をすべて読んでつなぐ。"""
    parts = [parse_file(p) for p in sorted(Path(tide_dir).glob(f"{STATION}_*.txt"))]
    if not parts:
        raise FileNotFoundError(f"潮位ファイルがありません: {tide_dir}")
    hs = pd.concat([p[0] for p in parts]).sort_index()
    ev = pd.concat([p[1] for p in parts]).sort_values("time").reset_index(drop=True)
    return hs[~hs.index.duplicated()], ev


def _hours(s: pd.Series) -> np.ndarray:
    """日時 → 1970-01-01 からの時間（時）。内部の時刻の単位（ns/us）に左右されないように Timedelta で割る。"""
    return ((pd.to_datetime(s) - pd.Timestamp("1970-01-01")) / pd.Timedelta(hours=1)).to_numpy(dtype=float)


def at_times(times: pd.Series, hs: pd.Series, ev: pd.DataFrame, lag_h: float = 0.0) -> pd.DataFrame:
    """各時刻（大村の締切時刻）の潮の状態。佐世保の時刻 t−lag の値を使う。日時だけで決まる。
      tide_level      潮位（cm。毎時の値を直線でつなぐ）
      tide_rate       1時間あたりの変化（cm/時。+＝上げ潮）
      tide_since_high 直前の満潮からの時間（時）／tide_since_low 直前の干潮からの時間（時）
      tide_range_day  その日（佐世保の暦日）の満潮の最高−干潮の最低（cm。大潮ほど大きい）
      tide_state      0=満潮付近・1=干潮付近（前後 NEAR_H 時間以内）・2=上げ潮・3=下げ潮
    """
    t = pd.to_datetime(times).reset_index(drop=True) - pd.Timedelta(hours=lag_h)
    x0 = _hours(pd.Series(hs.index))  # 時間単位（1970年からの時間）
    y0 = hs.to_numpy(dtype=float)
    xt = _hours(t)
    ok = t.notna().to_numpy() & (xt >= x0[0]) & (xt <= x0[-1])
    out = pd.DataFrame(np.nan, index=np.arange(len(t)), columns=TIDE_FEATURES)
    if not ok.any():
        return out
    xs = xt[ok]
    out.loc[ok, "tide_level"] = np.interp(xs, x0, y0)
    out.loc[ok, "tide_rate"] = np.interp(xs + 0.5, x0, y0) - np.interp(xs - 0.5, x0, y0)
    ex = _hours(ev["time"])
    near = np.full(ok.sum(), np.inf)
    near_kind = np.full(ok.sum(), -1)
    for kind, col in ((0, "tide_since_high"), (1, "tide_since_low")):
        e = ex[ev["kind"].to_numpy() == kind]
        i = np.searchsorted(e, xs, side="right")  # 直前の満潮（干潮）
        prev = np.where(i > 0, xs - e[np.clip(i - 1, 0, len(e) - 1)], np.nan)
        nxt = np.where(i < len(e), e[np.clip(i, 0, len(e) - 1)] - xs, np.nan)
        out.loc[ok, col] = prev
        dist = np.fmin(np.nan_to_num(prev, nan=np.inf), np.nan_to_num(nxt, nan=np.inf))
        closer = dist < near
        near = np.where(closer, dist, near)
        near_kind = np.where(closer, kind, near_kind)
    rate = out.loc[ok, "tide_rate"].to_numpy()
    state = np.where(near <= NEAR_H, near_kind, np.where(rate > 0, 2, 3))
    out.loc[ok, "tide_state"] = state
    day = ev.assign(d=ev["time"].dt.normalize()).groupby("d")["level"]
    rng = (day.max() - day.min())
    out.loc[ok, "tide_range_day"] = t[ok].dt.normalize().map(rng).to_numpy()
    return out


def deadline_times(race_date: pd.Series, deadline: pd.Series) -> pd.Series:
    """レース日（YYYY-MM-DD）と締切予定時刻（HH:MM）→ 日時。締切が空なら NaT。"""
    return pd.to_datetime(race_date.astype(str) + " " + deadline.fillna("").astype(str), errors="coerce",
                          format="%Y-%m-%d %H:%M")
