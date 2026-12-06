"""このPCでの自動更新（Windows のタスク スケジューラから 7〜23時に15分おきに起動する）。

公式サイトは GitHub のサーバーからの取得を拒否する（2026-12-07 確認、403）ため、取得と予測はこのPCで行い、
サイト用のデータ（site/data）と答え合わせの記録（state）だけを GitHub へ送る。公開は GitHub Actions が行う。

やること:
  1. scripts/daily_update.py を実行（番組表・直前情報・結果の取得 → 予測 → site/data を書き出し）
  2. site/data と state に変更があればコミットして GitHub へ送る

画面にウィンドウを出さないよう pythonw.exe から起動し、子のプロセスもウィンドウなしで動かす。
記録は data/logs/local_update.log（GitHub には送らない）。
"""
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "data" / "logs" / "local_update.log"
PYTHON = Path(sys.executable).with_name("python.exe")  # pythonw.exe から起動されても、子は出力を拾える python.exe で動かす
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
PUBLISH_PATHS = ["site/data", "state"]
TIMEOUT_SEC = 14 * 60  # 次の起動（15分後）と重ならないように


def log(msg: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def run(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout, creationflags=NO_WINDOW, env={**os.environ, "PYTHONIOENCODING": "utf-8"})


def main() -> int:
    try:
        r = run([str(PYTHON), "scripts/daily_update.py"], timeout=TIMEOUT_SEC)
    except subprocess.TimeoutExpired:
        log("daily_update が時間内に終わらなかったため打ち切り")
        return 1
    out = " / ".join(line for line in r.stdout.splitlines() if line.strip())
    log(f"daily_update 終了コード {r.returncode}: {out}")
    if r.returncode != 0:
        err = r.stderr.strip().splitlines()
        log("エラー内容: " + (err[-1] if err else "なし"))
        return r.returncode

    run(["git", "add", "--", *PUBLISH_PATHS])
    if run(["git", "diff", "--cached", "--quiet"]).returncode == 0:
        log("公開データに変更なし")
        return 0
    msg = f"予測を更新（自動） {datetime.now():%Y-%m-%d %H:%M}"
    c = run(["git", "commit", "-q", "-m", msg, "--", *PUBLISH_PATHS])
    if c.returncode != 0:
        log("コミット失敗: " + c.stderr.strip())
        return 1
    p = run(["git", "push", "-q", "origin", "main"], timeout=120)
    log("GitHub へ送信しました" if p.returncode == 0 else "送信失敗（次回まとめて送ります）: " + p.stderr.strip())
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
