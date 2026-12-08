"""予想AI 段階4：成長記録（docs/yoso_ai.md）。

- 記録（state/growth_log.json。公開する）：1件＝1つの出来事。
  反省（反省ノートの月ごとの控え）／対策（検証した案と、採用したかどうか）／学び直し（毎月の候補）／決まりの変更。
  対策・決まりの変更は手で書き足す。反省・学び直し・差し替えは自動で足す（daily_update・retrain・promote_model）。
- 推移：state/track.csv（公開後の答え合わせ）を月ごと・券種ごとに集計する（推奨の的中・1位の的中・穴の候補の的中）。
- 書き出し：site/data/growth.json（記録は新しい順、推移は古い順）。
払戻・回収率は扱わない。記録の失敗で予測の更新を止めないよう、呼び出し側は try で囲む。
"""
import json
from datetime import date

from . import combos, config, tracking

LOG_PATH = config.STATE_DIR / "growth_log.json"
OUT_PATH = config.SITE_DIR / "data" / "growth.json"
REFLECT_PATH = config.SITE_DIR / "data" / "reflection.json"
KINDS = ("反省", "対策", "学び直し", "決まりの変更")
STATUSES = ("採用", "不採用", "反映待ち", "見送り", "記録")  # 反映待ち＝検証で合格、本番への切り替えはユーザーの確認後
REFLECT_TOP = 3  # 月ごとの反省の控えに残す件数


def read_log() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    return json.loads(LOG_PATH.read_text(encoding="utf-8"))


def _save(log: list[dict]) -> None:
    config.STATE_DIR.mkdir(parents=True, exist_ok=True)
    log = sorted(log, key=lambda e: (e["date"], e["id"]))
    LOG_PATH.write_bytes((json.dumps(log, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))


def put(entry: dict) -> None:
    """同じ id があれば置き換え、なければ足す。"""
    assert entry["kind"] in KINDS and entry["status"] in STATUSES, entry
    log = [e for e in read_log() if e["id"] != entry["id"]]
    _save(log + [entry])


def note_reflection(day: str) -> bool:
    """その月の反省の控えがまだなければ、今の反省ノート（直近90日）の上位を控える。足したら True。"""
    eid = f"reflect_{day[:7]}"
    if any(e["id"] == eid for e in read_log()) or not REFLECT_PATH.exists():
        return False
    w = json.loads(REFLECT_PATH.read_text(encoding="utf-8"))["windows"][0]
    if not w.get("races"):
        return False
    items = [f"{x['label']}：{'1着' if x['what'] == 'win' else '2着以内'}を予測 {x['pred']:.0%} → 実際 {x['actual']:.0%}"
             for x in w["notes"][:REFLECT_TOP]]
    put({"id": eid, "date": day, "kind": "反省", "status": "記録",
         "title": f"{int(day[5:7])}月の反省ノート（直近{w['days']}日）",
         "detail": f"{w['from']}〜{w['to']}・{w['races']:,}レースの予測と実際を比べた",
         "why": "", "what": "", "items": items,
         "check": f"偶然では説明しにくいずれ {len(w['notes'])}件" if w["notes"] else "大きなずれは見つからなかった",
         "reason": ""})
    return True


def note_retrain(day: str, valid: list[str], rec: dict, logloss: dict, cur_logloss: dict | None,
                 ok: bool, adjust: dict | None) -> None:
    """毎月の学び直しの結果。rec＝券種→推奨の的中率、logloss＝券種→対数損失（cur_logloss は今のモデル）。"""
    def ll(bt):
        a = f"{logloss[bt]:.3f}"
        return f"{cur_logloss[bt]:.3f}→{a}" if cur_logloss else a
    better = cur_logloss and logloss["nirenpuku"] < cur_logloss["nirenpuku"]
    check = ("合格の目安を満たした" if ok else "合格の目安を満たさなかった") + \
        ("。確率の数字が、今のモデルより実際の当たり方に近い" if better else "")
    detail = (f"直近1年（{valid[0]}〜{valid[1]}）。推奨の的中 2連複 {rec['nirenpuku']:.1%}・3連複 {rec['sanrenpuku']:.1%}・"
              f"3連単 {rec['sanrentan']:.1%}。確率のずれ（対数損失。小さいほど良い）2連複 {ll('nirenpuku')}")
    put({"id": f"retrain_{day}", "date": day, "kind": "学び直し", "status": "反映待ち" if ok else "見送り",
         "title": "毎月の学び直し（最新のデータで作り直した候補）",
         "why": "新しいレースの結果を学びに入れるため",
         "what": "直近2年で学び直し、確率の補正の値も決め直す" + _adjust_text(adjust),
         "check": check, "detail": detail,
         "reason": "本番への切り替えは確認してから" if ok else "合格の目安を満たさなかったため、今のモデルを続ける"})


def _adjust_text(adjust: dict | None) -> str:
    b = ((adjust or {}).get("c1") or {}).get("b")
    return f"（2連複の確率の補正 {b:.2f}乗）" if b else "（確率の補正はなし）"


def note_promote(day: str, train_range: list[str]) -> None:
    """候補を本番に差し替えたら、いちばん新しい反映待ちの学び直しと、
    差し替えで本番に入る対策（on_promote）を「採用」にする。"""
    log = read_log()
    waiting = [e for e in log if e["kind"] == "学び直し" and e["status"] == "反映待ち"]
    note = f"{day}に本番へ差し替え（学習 {train_range[0]}〜{train_range[1]}）"
    if waiting:
        max(waiting, key=lambda x: x["date"]).update(status="採用", adopted=day, reason=note)
    for e in log:
        if e.get("on_promote") and e["status"] == "反映待ち":
            e.update(status="採用", adopted=day, reason=f"{e['reason']}。{note}")
            e.pop("on_promote")
    _save(log)


def monthly() -> list[dict]:
    """公開後の答え合わせを月ごと・券種ごとに集計（古い順）。"""
    rows = tracking._read()  # noqa: SLF001（記録の読み方を1か所にそろえる）
    out = []
    for m in sorted({r["date"][:7] for r in rows}):
        mr = [r for r in rows if r["date"].startswith(m)]
        bets = {}
        for bt in combos.BET_TYPES:
            rs = [r for r in mr if r["bet_type"] == bt]
            if not rs:
                continue
            rec = [r for r in rs if r["recommended"] == "1"]
            ana = [r for r in rs if r.get("ana_hit") not in (None, "")]
            rough = [r for r in ana if r["rough"] == "1"]
            cnt = lambda xs, k: sum(int(x[k]) for x in xs)  # noqa: E731
            bets[bt] = {"races": len(rs), "top1": cnt(rs, "top1_hit"),
                        "rec_races": len(rec), "rec_hit": cnt(rec, "top1_hit"),
                        "ana_races": len(ana), "ana_hit": cnt(ana, "ana_hit"),
                        "rough_races": len(rough), "rough_hit": cnt(rough, "ana_hit")}
        out.append({"month": m, "days": len({r["date"] for r in mr}),
                    "from": min(r["date"] for r in mr), "to": max(r["date"] for r in mr), "bets": bets})
    return out


def write() -> None:
    log = sorted(read_log(), key=lambda e: (e["date"], e["id"]), reverse=True)
    out = {"updated": date.today().isoformat(), "log": log, "months": monthly()}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_bytes(json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
