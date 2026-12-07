"""結果が出たレースの「振り返りの所感」を、データから決まった型の文章で作る（AIは使わない）。

材料: 決まり手・進入コース・スタートタイミング（結果）、展示タイム・級別（レース前）、モデルの見立て（各艇の1着確率）。
所感はデータからの推測であり、理由を断定しない書き方にする。
"""
from . import combos

# 決まり手の短い説明（専門用語に説明を添える）
TECHNIQUE_TEXT = {
    "逃げ": "1コースの艇が最初のターンを先に回り、そのまま先頭を守る勝ち方",
    "差し": "先に回った艇の内側をすり抜けて前に出る勝ち方",
    "まくり": "外側の艇が、内側の艇の外を回って一気に追い抜く勝ち方",
    "まくり差し": "外側の艇が、内側の艇の間を縫って先頭の内側に入る勝ち方",
    "抜き": "最初のターンの後、レースの途中で追い抜く勝ち方",
    "恵まれ": "前の艇の反則や事故で、繰り上がった1着",
}
STRONG_WIND_M = 5  # これ以上の風速を「風が強い」とみなす
SLOW_ST_GAP = 0.05  # 平均よりこれ以上遅いスタートを「遅れた」とみなす


def win_probs(p_sanrentan: list[float]) -> dict[int, float]:
    """3連単120通りの確率から、各艇の1着確率を出す。"""
    out = {b: 0.0 for b in range(1, 7)}
    for lab, p in zip(combos.BET_TYPES["sanrentan"][1], p_sanrentan):
        out[int(lab.split("-")[0])] += p
    return out


def top2_probs(p_nirenpuku: list[float]) -> dict[int, float]:
    """2連複15通りの確率から、各艇の2着以内確率を出す。"""
    out = {b: 0.0 for b in range(1, 7)}
    for lab, p in zip(combos.BET_TYPES["nirenpuku"][1], p_nirenpuku):
        for b in lab.split("-"):
            out[int(b)] += p
    return out


def _is_fav(boat: int, p: dict) -> bool:
    if not p.get("sanrentan"):
        return False
    wp = win_probs(p["sanrentan"])
    return max(wp, key=wp.get) == boat


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%" if x >= 0.01 else "1%未満"


def _st(v: float) -> str:
    return f"{abs(v):.2f}秒"


def _course(c: int) -> str:
    """コースの言い方（端だけ言葉を添える）。"""
    return {1: "いちばん内側の1コース", 6: "いちばん外側の6コース"}.get(c, f"{c}コース")


def make_review(finish: list[int], technique: str | None, course_of: dict[int, int], st: dict[int, float],
                exhibit: dict[int, float], wind_m: float | None, p: dict[str, list[float]]) -> list[str]:
    """所感の文を返す。順番は「何が起きたか → 予測とのずれ → 要因（スタート・展示・前付け・風）」。
    finish は1着からの艇番、course_of は艇番→進入コース、st は艇番→ST、exhibit は艇番→展示タイム、
    p はサイト用の確率（券種→LABELS順の配列）。"""
    if not finish:
        return []
    w = finish[0]
    lines = []

    # 1) 何が起きたか（決まり手と進入）
    c = course_of.get(w)
    where = f"（{_course(c)}）" if c and c != w else (f"（{_course(c)}）" if c in (1, 6) else "")
    if technique in TECHNIQUE_TEXT:
        lines.append(f"{w}号艇{where}が「{technique}」で1着。{technique}＝{TECHNIQUE_TEXT[technique]}です。")
    else:
        lines.append(f"{w}号艇{where}が1着。")

    # 2) 予測とのずれ
    if p.get("sanrentan"):
        wp = win_probs(p["sanrentan"])
        fav = max(wp, key=wp.get)
        rank_w = sorted(wp, key=wp.get, reverse=True).index(w) + 1
        if fav == w:
            lines.append(f"予測でも{w}号艇がいちばん1着に近いと見ており（1着になる確率{_pct(wp[w])}）、予測どおりでした。")
        else:
            fr = finish.index(fav) + 1 if fav in finish else None
            lines.append(f"予測でいちばん1着に近いと見ていたのは{fav}号艇（{_pct(wp[fav])}）で、"
                         + (f"結果は{fr}着でした。" if fr else "上位に入りませんでした。"))
            tail = "起こりうる範囲の結果でした。" if wp[w] >= 0.10 else "予測では起こりにくいと見ていた結果でした。"
            lines.append(f"勝った{w}号艇の1着確率は{_pct(wp[w])}（6艇中{rank_w}番目）で、{tail}")
    if len(finish) >= 2 and p.get("nirenpuku"):
        s2 = finish[1]
        tp = top2_probs(p["nirenpuku"])
        third = f"3着は{finish[2]}号艇。" if len(finish) >= 3 else ""
        lines.append(f"2着は{s2}号艇（予測で2着以内に入る確率{_pct(tp[s2])}）。{third}")

    # 3) 要因：前付け
    moved = [b for b, cc in course_of.items() if cc < b]
    if moved:
        lines.append(f"{'・'.join(f'{b}号艇' for b in sorted(moved))}が番号より内側のコースに入ったため（前付け）、"
                     "並びが番号どおりではありませんでした。")

    # 4) 要因：スタート（0に近いほど早い）
    valid = {b: v for b, v in st.items() if v is not None and v >= 0}
    flying = sorted(b for b, v in st.items() if v is not None and v < 0)
    if flying:
        lines.append(f"{'・'.join(f'{b}号艇' for b in flying)}はフライング（合図より早く出る反則）で、"
                     "レースの形が大きく変わったかもしれません。")
    if len(valid) >= 4:
        fastest = min(valid, key=valid.get)
        avg = sum(valid.values()) / len(valid)
        if fastest == w:
            lines.append(f"{w}号艇のスタートは{_st(valid[w])}（0に近いほど早い）で6艇の中で一番早く、"
                         "これが勝ちにつながったとみられます。")
        inner = next((b for b, cc in course_of.items() if cc == 1), None)
        if inner and inner in valid and inner not in finish[:2] and valid[inner] - avg >= SLOW_ST_GAP:
            rank = finish.index(inner) + 1 if inner in finish else None
            lines.append(f"1コース（いちばん内側）の{inner}号艇はスタートが{_st(valid[inner])}と遅れ"
                         + (f"、{rank}着でした。" if rank else "ました。"))

    # 5) 要因：展示タイム（小さいほど速い）
    ex = {b: v for b, v in exhibit.items() if v}
    if w in ex and len(ex) >= 4:
        order = sorted(ex, key=ex.get)
        k = order.index(w) + 1
        if k == 1:
            lines.append("展示タイム（レース前の試し走りのタイム）も6艇で一番速く、エンジンの調子が良かったのかもしれません。")
        elif k >= len(order) - 1 and not _is_fav(w, p):  # 本命が勝ったときは「予想しにくい」と言わない
            lines.append(f"{w}号艇の展示タイムは{len(order)}艇中{k}番目と目立たず、レース前の様子からは予想しにくい1着でした。")

    # 6) 要因：水面
    if wind_m is not None and wind_m >= STRONG_WIND_M:
        lines.append(f"風速{wind_m:.0f}m（強め）で水面が荒れ、結果に影響したかもしれません。")
    return lines
