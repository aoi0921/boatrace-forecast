"""このPCでの自動更新（Windows のタスク スケジューラから 7〜23時に15分おきに起動する）。

公式サイトは GitHub のサーバーからの取得を拒否する（2026-12-07 確認、403）ため、取得と予測はこのPCで行い、
サイト用のデータ（site/data）と答え合わせの記録（state）だけを GitHub へ送る。公開は GitHub Actions が行う。

やること:
  1. scripts/daily_update.py を実行（番組表・直前情報・結果の取得 → 予測 → site/data を書き出し）
  2. site/data と state に変更があればコミットして GitHub へ送る

画面にウィンドウを出さないよう pythonw.exe から起動し、子のプロセスもウィンドウなしで動かす。
記録は data/logs/local_update.log（GitHub には送らない）。
"""
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# このPCだけの追加処理（scripts/local_hooks.py があれば使う。無ければ何もしない）
try:
    import local_hooks  # noqa: E402
except ImportError:
    local_hooks = None

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "data" / "logs" / "local_update.log"
PYTHON = Path(sys.executable).with_name("python.exe")  # pythonw.exe から起動されても、子は出力を拾える python.exe で動かす
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
PUBLISH_PATHS = ["site/data", "site/are", "state"]
TIMEOUT_SEC = 14 * 60  # 次の起動（15分後）と重ならないように
ERR_STATE = ROOT / "data" / "official_errors.json"
ALERT_AFTER = 3  # この回数続けてエラーになったら知らせる（2026-12-16 ユーザー指示）
NET_ERRORS = ("requests.exceptions", "ConnectionError", "Timeout", "HTTPError", "RemoteDisconnected", "SSLError")


def log(msg: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def run(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    """コマンドを実行する。時間切れのときは子孫のプロセスまでまとめて止める。

    Windows の仮想環境の python.exe は「起動役」が本体の python を別プロセスで起こすため、
    subprocess.run の打ち切りでは起動役しか止まらず、本体が残って出力待ちのまま固まることがある
    （2026-12-08 に4時間以上止まった）。taskkill /T で本体ごと止める。
    """
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace", creationflags=NO_WINDOW,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, creationflags=NO_WINDOW)
        try:
            proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def notify(title: str, body: str) -> None:
    """このPCの画面の右下に通知を出す（Windows のトースト通知）。失敗しても更新は続ける。"""
    ps = ("[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null;"
          "$x = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
          "$t = $x.GetElementsByTagName('text');"
          "$t.Item(0).AppendChild($x.CreateTextNode($env:BR_TITLE)) > $null;"
          "$t.Item(1).AppendChild($x.CreateTextNode($env:BR_BODY)) > $null;"
          "$app = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe';"
          "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show([Windows.UI.Notifications.ToastNotification]::new($x))")
    env = {**os.environ, "BR_TITLE": title, "BR_BODY": body}
    try:
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True, timeout=60,
                       env=env, creationflags=NO_WINDOW)
    except Exception as e:  # noqa: BLE001
        log(f"通知を出せませんでした: {e}")
    # 「応答不可」などで右下の通知が出ないことがあるため、閉じるまで残る小さな窓も出す（待たずに次へ進む）
    try:
        popup = "(New-Object -ComObject WScript.Shell).Popup($env:BR_BODY, 0, $env:BR_TITLE, 48 + 4096) > $null"
        subprocess.Popen(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", popup], env=env,
                         creationflags=NO_WINDOW)
    except Exception as e:  # noqa: BLE001
        log(f"知らせの窓を出せませんでした: {e}")


def error_kind(r: subprocess.CompletedProcess | None) -> str | None:
    """この回の更新がエラーなら、その種類。正常なら None。r が None は時間切れ。"""
    if r is None:
        return "更新が時間内に終わらなかった"
    if "アクセス制限の合図" in r.stdout:
        return "公式サイトがアクセスを拒否した（403/429）"
    if r.returncode != 0:
        if any(k in r.stderr for k in NET_ERRORS):
            return "公式サイトにつながらない、またはエラーを返した"
        return "更新の処理でエラーが出た"
    return None


def track_errors(kind: str | None) -> None:
    """続けてエラーになった回数を数え、ALERT_AFTER 回目で知らせる。正常に戻ったらそれも知らせる。"""
    try:
        st = json.loads(ERR_STATE.read_text(encoding="utf-8")) if ERR_STATE.exists() else {}
    except ValueError:
        st = {}
    now = f"{datetime.now():%Y-%m-%d %H:%M}"
    if kind is None:
        if st.get("alerted"):
            notify("ボートレース予測：更新が戻りました", f"{now} の自動更新は正常に終わりました。")
            log("エラーが続いていた更新が戻りました")
        st = {"count": 0, "alerted": False}
    else:
        st = {"count": st.get("count", 0) + 1, "alerted": st.get("alerted", False),
              "since": st.get("since") or now, "last": now, "kind": kind}
        if st["count"] >= ALERT_AFTER and not st["alerted"]:
            notify("ボートレース予測：公式サイトのエラーが続いています",
                   f"{st['count']}回続けてエラー（{st['since']}から）。最後：{kind}")
            log(f"{st['count']}回続けてエラーのため通知しました：{kind}")
            st["alerted"] = True
    ERR_STATE.parent.mkdir(parents=True, exist_ok=True)
    ERR_STATE.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
    if local_hooks and hasattr(local_hooks, "on_error_state"):  # このPCだけの追加処理（あれば）
        try:
            local_hooks.on_error_state(st)
        except Exception as e:  # noqa: BLE001
            log(f"追加処理に失敗: {e}")


def main() -> int:
    # 起動したことを先に残す（タスクが動いたのに止まったのか、そもそも起動しなかったのかを見分けるため。2026-12-10）
    log("開始")
    try:
        r = run([str(PYTHON), "scripts/daily_update.py"], timeout=TIMEOUT_SEC)
    except subprocess.TimeoutExpired:
        log("daily_update が時間内に終わらなかったため打ち切り")
        track_errors(error_kind(None))
        return 1
    track_errors(error_kind(r))
    out = " / ".join(line for line in r.stdout.splitlines() if line.strip())
    log(f"daily_update 終了コード {r.returncode}: {out}")
    if r.returncode != 0:
        err = r.stderr.strip().splitlines()
        log("エラー内容: " + (err[-1] if err else "なし"))
        return r.returncode

    if local_hooks:  # このPCだけの追加処理（あれば）
        local_hooks.before_push(log)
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


LOCK = Path(__file__).resolve().parents[1] / "data" / "local_update.lock"
LOCK_STALE_SEC = 25 * 60  # 実行の上限（20分）より長く残っている印は、途中で止まった残りとみなす


def _take_lock() -> bool:
    """二重起動を防ぐ。予定を2つのタスクに分けて登録しているため（2026-12-13）。取れたら True。"""
    try:
        if LOCK.exists() and datetime.now().timestamp() - LOCK.stat().st_mtime > LOCK_STALE_SEC:
            LOCK.unlink()
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def _release_lock() -> None:
    """自分が付けた印だけを消す（休止から戻った古い回が、新しい回の印を消さないように。2026-12-31）。"""
    try:
        if LOCK.read_text().strip() == str(os.getpid()):
            LOCK.unlink()
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    if not _take_lock():
        log("前の更新がまだ動いているため、今回は見送り")
        sys.exit(0)
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001  pythonw では画面に出ないため、思わぬ失敗も記録に残す
        log(f"思わぬエラーで中断: {type(e).__name__}: {e}")
        sys.exit(1)
    finally:
        _release_lock()
