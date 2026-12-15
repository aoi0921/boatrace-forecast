"""学び直しの候補（models/candidate/）を本番に差し替える。ユーザーの了承を得てから実行する。

今の本番モデルは models/archive/<学習の最終日>/ に退避するので、戻すときはそこから書き戻せる。
差し替え後は次回の自動更新から新しいモデルで予測する（締切を過ぎた予測は書き換えない）。

実行: uv run python scripts/promote_model.py
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boatrace import config, growth  # noqa: E402

FILES = ("win.txt", "top2.txt", "meta.json", "ana_valid.json")
# 無くても差し替えはできるもの。候補に無ければ本番からも消す（別のモデルの値が残らないように）
#   rank_calib.json … 予想AIの「過去1年の実績」
#   stage2.txt / stage3.txt … 方式 "stage"（段階型）の2着・3着のモデル。方式 "win"/"top2" の候補には無い
OPTIONAL = ("rank_calib.json", "stage2.txt", "stage3.txt")


def main() -> int:
    cand = config.MODEL_DIR / "candidate"
    if not all((cand / f).exists() for f in FILES):
        print("候補がありません（先に scripts/retrain.py を実行）")
        return 1
    if json.loads((cand / "meta.json").read_text(encoding="utf-8"))["method"] == "stage" and not all(
            (cand / f).exists() for f in ("stage2.txt", "stage3.txt")):
        print("候補の方式が stage なのに stage2.txt・stage3.txt がありません（差し替えを中止）")
        return 1
    cur = json.loads((config.MODEL_DIR / "meta.json").read_text(encoding="utf-8"))
    archive = config.MODEL_DIR / "archive" / cur["train_range"][1]
    archive.mkdir(parents=True, exist_ok=True)
    for f in FILES + OPTIONAL:
        if (config.MODEL_DIR / f).exists():
            shutil.copy2(config.MODEL_DIR / f, archive / f)
    for f in FILES:
        shutil.copy2(cand / f, config.MODEL_DIR / f)
    for f in OPTIONAL:  # 候補に無ければ、旧モデルの数字を残さない（別のモデルの実績になるため）
        if (cand / f).exists():
            shutil.copy2(cand / f, config.MODEL_DIR / f)
        else:
            (config.MODEL_DIR / f).unlink(missing_ok=True)
    new = json.loads((config.MODEL_DIR / "meta.json").read_text(encoding="utf-8"))
    print(f"差し替えました: 学習 {new['train_range'][0]}〜{new['train_range'][1]}（旧モデルは {archive}）")
    try:  # 成長記録（予想AI 段階4）：反映待ちの学び直しを「採用」にする
        from datetime import date
        growth.note_promote(date.today().isoformat(), new["train_range"])
        growth.write()
    except Exception as e:  # noqa: BLE001
        print(f"成長記録の更新に失敗: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
