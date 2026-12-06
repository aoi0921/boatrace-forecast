"""フェーズ2: 基準値（モデルを使わない単純な予想）の的中率・回収率を出す。

- 検証期間 = 直近1年（config.VALID_START〜FULL_END）、学習期間 = それより前。時系列で分割（ランダム分割はしない）。
- 学習期間から決める基準（場ごとの最頻組など）は、学習期間のデータだけで決めてから検証期間に当てる。
- 使う情報はレース前に分かるもの（番組表の級別・全国勝率）だけ。結果列（res_）は正解ラベルとしてのみ使う。
- 対象は「2連複の払戻があるレース」。中止・2連複不成立・全艇F（返還）・結果なしは除外する（買っても返還になるため）。

実行: uv run python scripts/baseline.py   （結果は docs/phase2_report.md の元になる表を標準出力に出す）
"""
import itertools
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boatrace import config  # noqa: E402

COMBOS = ["-".join(map(str, c)) for c in itertools.combinations(range(1, 7), 2)]  # 15通り
STAKE = 100  # 1点100円で買った想定の回収率


def load(con, start: str, end: str):
    """{race_id: (venue_code, {的中組}, {組: 払戻}, {艇番: (級別, 全国勝率)})} を返す。"""
    races = {}
    for rid, vc in con.execute(
        "SELECT race_id, venue_code FROM races WHERE race_date BETWEEN ? AND ? AND res_status='成立'", (start, end)
    ):
        races[rid] = [vc, set(), {}, {}]
    for rid, combo, amount in con.execute(
        "SELECT p.race_id, p.combo, p.amount FROM payouts p JOIN races r USING(race_id) "
        "WHERE p.bet_type='2連複' AND r.race_date BETWEEN ? AND ?", (start, end)
    ):
        if rid in races:
            races[rid][1].add(combo)
            races[rid][2][combo] = amount
    for rid, boat, cls, nat in con.execute(
        "SELECT e.race_id, e.boat_no, e.racer_class, e.nat_win_rate FROM entries e JOIN races r USING(race_id) "
        "WHERE r.race_date BETWEEN ? AND ?", (start, end)
    ):
        if rid in races:
            races[rid][3][boat] = (cls, nat or 0.0)
    return {k: v for k, v in races.items() if v[1]}  # 払戻が無いもの（全艇F・結果なし）は除外


def score(races: dict, pick) -> tuple[int, int, float, float]:
    """pick(race) -> 組 or None（買わない）。(対象数, 的中数, 的中率, 回収率) を返す。"""
    n = hit = ret = 0
    for r in races.values():
        c = pick(r)
        if c is None:
            continue
        n += 1
        if c in r[1]:
            hit += 1
            ret += r[2][c]
    return n, hit, (hit / n if n else 0.0), (ret / (n * STAKE) if n else 0.0)


def combo_of(a: int, b: int) -> str:
    return f"{min(a, b)}-{max(a, b)}"


def top2_by_rate(r):
    boats = sorted(r[3].items(), key=lambda kv: -kv[1][1])
    return combo_of(boats[0][0], boats[1][0]) if len(boats) >= 2 else None


def boat1_and_best_other(r):
    others = sorted(((b, v) for b, v in r[3].items() if b != 1), key=lambda kv: -kv[1][1])
    return combo_of(1, others[0][0]) if 1 in r[3] and others else None


def row(name, res, note=""):
    n, hit, rate, roi = res
    return f"| {name} | {n:,} | {hit:,} | {rate:.1%} | {roi:.1%} | {note} |"


def main() -> None:
    con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    train = load(con, config.FULL_START, config.TRAIN_END)
    valid = load(con, config.VALID_START, config.FULL_END)
    print(f"学習 {config.FULL_START}〜{config.TRAIN_END}: {len(train):,}レース / "
          f"検証 {config.VALID_START}〜{config.FULL_END}: {len(valid):,}レース\n")

    head = "| 予想方法 | 対象レース | 的中 | 的中率 | 回収率 | 備考 |\n|---|---|---|---|---|---|"

    # 1) 毎回同じ組を買う（15通りすべて）
    print("## 1. 毎回同じ組を買った場合（検証期間）\n" + head)
    fixed = sorted(((c, score(valid, lambda r, c=c: c)) for c in COMBOS), key=lambda x: -x[1][2])
    for c, res in fixed:
        print(row(f"常に {c}", res))
    print(f"| （参考）でたらめに1組 | | | {1/15:.1%} | | 15通りから1つ |\n")

    # 2) レース前の情報を使う単純ルール
    print("## 2. レース前の情報を使う単純ルール（検証期間）\n" + head)
    print(row("全国勝率の上位2艇", score(valid, top2_by_rate)))
    print(row("1号艇＋残り5艇で全国勝率が最上位の艇", score(valid, boat1_and_best_other)))

    # 場ごとの最頻組（学習期間で決めて検証期間に当てる）
    freq = defaultdict(Counter)
    for r in train.values():
        for c in r[1]:
            freq[r[0]][c] += 1
    best_by_venue = {vc: cnt.most_common(1)[0][0] for vc, cnt in freq.items()}
    print(row("場ごとの最頻組（学習期間で決定）", score(valid, lambda r: best_by_venue.get(r[0])),
              "選ばれた組: " + "・".join(f"{c}={n}場" for c, n in Counter(best_by_venue.values()).most_common())))
    # 参考：締切時点のオッズ1番人気。締切後に確定する情報なので予想には使えない（市場の実力の目安としてだけ示す）
    fav = con.execute(
        "SELECT COUNT(DISTINCT p.race_id) FROM payouts p JOIN races r USING(race_id) "
        "WHERE p.bet_type='2連複' AND p.popularity=1 AND r.res_status='成立' AND r.race_date BETWEEN ? AND ?",
        (config.VALID_START, config.FULL_END),
    ).fetchone()[0]
    print(f"| （参考）2連複の1番人気 | {len(valid):,} | {fav:,} | {fav / len(valid):.1%} | | 締切オッズ。予想には使えない目安 |")
    print()

    # 3) 「推奨レース」の素朴な版：学習期間で 1-2 の的中率が高かった場だけ買う
    print("## 3. 素朴な「推奨レース」：学習期間で『常に1-2』がよく当たった場だけ買う（検証期間）\n" + head)
    train_rate = {vc: score({k: v for k, v in train.items() if v[0] == vc}, lambda r: "1-2")[2] for vc in freq}
    ranked = sorted(train_rate, key=lambda vc: -train_rate[vc])
    for k in (1, 3, 6):
        chosen = set(ranked[:k])
        names = "・".join(config.VENUES[v] for v in ranked[:k])
        print(row(f"上位{k}場で 1-2", score(valid, lambda r, s=chosen: "1-2" if r[0] in s else None), names))
    a1 = score(valid, lambda r: "1-2" if r[3].get(1, ("", 0))[0] == "A1" else None)
    print(row("1号艇がA1級のレースだけ 1-2", a1))
    a1b = score(valid, lambda r: boat1_and_best_other(r) if r[3].get(1, ("", 0))[0] == "A1" else None)
    print(row("1号艇がA1級のレースだけ 1号艇＋勝率最上位", a1b))
    print()

    # 4) サイト表示（上位10組）の基準：場ごとの出現頻度順に並べたとき、上位k組に正解が入る割合
    print("## 4. 上位k組に正解が入る割合（場ごとの出現頻度順・学習期間で決定、検証期間）\n"
          "| 上位k組 | 含まれる割合 |\n|---|---|")
    order = {vc: [c for c, _ in cnt.most_common()] + [c for c in COMBOS if c not in cnt] for vc, cnt in freq.items()}
    for k in (1, 3, 5, 10):
        inside = sum(1 for r in valid.values() if r[1] & set(order[r[0]][:k]))
        print(f"| 上位{k}組 | {inside / len(valid):.1%} |")


if __name__ == "__main__":
    main()
