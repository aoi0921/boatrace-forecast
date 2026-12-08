"""予測順位ごとの「実際に当たった割合」（予想AIが、利用者の予想について過去の実績を示すため）。

検証期間（直近1年。モデルの学習期間より後）の予測と結果だけで作るので、答えは混ざらない。
1組あたりの的中率＝その順位帯に入った正解の組の数 ÷（レース数 × 順位帯の組の数）。
あわせて、その順位帯の予測確率の平均を載せ、予測の確率が実際と合っているかを確かめられるようにする。
"""
import numpy as np

# 券種ごとの順位帯の区切り（各帯の最後の順位）
BANDS = {"nirenpuku": [1, 2, 3, 5, 8, 15],
         "sanrenpuku": [1, 2, 3, 5, 10, 20],
         "sanrentan": [1, 3, 6, 10, 20, 40, 120]}


def rank_calib(ids, probs: dict, pays: dict, labels_of: dict) -> dict:
    """ids＝レースID（行の並び）、probs＝券種→(レース, 組)、pays＝券種→{レースID: {正解の組: 払戻}}、
    labels_of＝券種→組の並び。戻り値＝券種→[{from, to, races, hit, p}]。"""
    out = {}
    for bt, ends in BANDS.items():
        p = probs[bt]
        labels = labels_of[bt]
        pos = {lab: i for i, lab in enumerate(labels)}
        order = np.argsort(-p, axis=1, kind="stable")
        rank = np.empty_like(order)
        rank[np.arange(len(ids))[:, None], order] = np.arange(1, p.shape[1] + 1)  # 組 → 予測順位
        hits = np.zeros(len(ends))
        n = 0
        used = []
        for i, rid in enumerate(ids):
            pay = pays[bt].get(rid)
            if not pay:
                continue
            n += 1
            used.append(i)
            for lab in pay:
                if lab in pos:
                    hits[np.searchsorted(ends, rank[i, pos[lab]])] += 1
        sp = np.sort(p[used], axis=1)[:, ::-1]
        rows, start = [], 1
        for k, end in enumerate(ends):
            size = end - start + 1
            rows.append({"from": start, "to": end, "races": n,
                         "hit": float(hits[k] / (n * size)) if n else None,
                         "p": float(sp[:, start - 1:end].mean()) if n else None})
            start = end + 1
        out[bt] = rows
    return out
