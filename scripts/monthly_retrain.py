"""月1回の学び直し（タスク スケジューラから起動。画面なし）。

1. 直近 BACKFILL_DAYS 日で、競走成績が入っていない日の番組表・競走成績を一括ダウンロードから取り込む
   （PCを起動していなかった日の穴埋め）
2. 同じ期間で、直前情報（展示・チルトなど）が未取得のレースを3秒間隔で取りに行く
3. scripts/retrain.py で候補を作る（本番は差し替えない。結果は data/logs/retrain_YYYYMMDD.md）

途中で止まったとき（PCの電源を切った等）は、data/retrain_pending.json が残る。
`--resume` で起動されたとき（PCの起動時と1時間ごと）、この印があれば続きから行う（2026-12-08 ユーザー指示）。
取得済みのページは保存してあり、取り込み済みのレースは飛ばすので、何度起動しても続きから進む。
公式サイトへのアクセス間隔は、自動更新と同時に動いても合わせて3秒以上空ける（http_client のファイルロック）。
実行中は Windows にスリープしないよう要求する（設定は変えない。終了で自動解除）。

実行: pythonw scripts/monthly_retrain.py           … 毎月1日の夜（新しく始める）
      pythonw scripts/monthly_retrain.py --resume  … 印があるときだけ続きを行う
"""
import ctypes
import json
import os
import msvcrt
import subprocess
import sys
import traceback
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from boatrace import config, db, pipeline  # noqa: E402
from boatrace.http_client import AccessRestricted  # noqa: E402

BACKFILL_DAYS = 45
REST_HOURS = 6        # 403/429（アクセスを控える合図）を受けたら、この時間は再開しない
MAX_FAILURES = 5      # 続けて失敗したら自動では再開せず、ログで知らせる（要確認）
LOG = config.DATA_DIR / "logs" / "monthly_retrain.log"
PENDING = config.DATA_DIR / "retrain_pending.json"
LOCK = config.DATA_DIR / "monthly_retrain.lock"
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def read_pending() -> dict | None:
    return json.loads(PENDING.read_text(encoding="utf-8")) if PENDING.exists() else None


def write_pending(p: dict) -> None:
    PENDING.write_bytes(json.dumps(p, ensure_ascii=False).encode("utf-8"))


def fetch(p: dict) -> None:
    """抜けの穴埋め。期間は始めた日で固定する（日をまたいで再開しても対象が変わらない）。"""
    start, end = date.fromisoformat(p["start"]), date.fromisoformat(p["end"])
    con = db.connect()
    try:
        have = {r[0] for r in con.execute(
            "SELECT DISTINCT r.race_date FROM races r JOIN payouts p USING(race_id) WHERE r.race_date BETWEEN ? AND ?",
            (start.isoformat(), end.isoformat()))}
        missing = [d for d in pipeline.daterange(start, end) if d.isoformat() not in have]
        for d in missing:
            pipeline.load_daily_files(con, d)
        log(f"番組表・競走成績の穴埋め {len(missing)}日")
        pipeline.load_beforeinfo(con, start, end, skip_done=True)
        con.commit()
        log("直前情報の穴埋め 完了")
    finally:
        con.close()


def run(resume: bool) -> int:
    p = read_pending()
    now = datetime.now()
    if resume:
        if not p:
            return 0  # 続きはない
        if p.get("rest_until") and now.isoformat() < p["rest_until"]:
            return 0
        if p.get("failures", 0) >= MAX_FAILURES:
            return 0
        log(f"続きから再開（{p['started']} に開始した分）")
    else:
        today = date.today()
        p = {"started": now.isoformat(timespec="minutes"), "start": (today - timedelta(days=BACKFILL_DAYS)).isoformat(),
             "end": (today - timedelta(days=1)).isoformat(), "fetched": False, "failures": 0}
        write_pending(p)
        log(f"開始（穴埋めの期間 {p['start']}〜{p['end']}）")

    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    if not p["fetched"]:
        try:
            fetch(p)
        except AccessRestricted as e:
            p["rest_until"] = (now + timedelta(hours=REST_HOURS)).isoformat(timespec="minutes")
            write_pending(p)
            log(f"アクセスを控える合図のため中断し、{p['rest_until']} 以降に再開: {e}")
            return 0
        except Exception:
            p["failures"] = p.get("failures", 0) + 1
            write_pending(p)
            log(f"取得でエラー（{p['failures']}回目、次の起動で再開）: "
                + traceback.format_exc().strip().splitlines()[-1])
            return 1
        p["fetched"] = True
        p["failures"] = 0
        p.pop("rest_until", None)
        write_pending(p)

    env = dict(os.environ, PYTHONIOENCODING="utf-8")  # 子の出力を UTF-8 に（読み取り側と合わせる）
    # 2026-12-18 から決まり手の傾向入りで学び直す（本番を決まり手入りに差し替えたため。CLAUDE.md）
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "retrain.py"), "--technique"], cwd=ROOT, capture_output=True, env=env,
                       text=True, encoding="utf-8", errors="replace")
    last = [x for x in r.stdout.splitlines() if x.startswith("**")]
    log(f"学び直し 終了コード {r.returncode}: {last[-1] if last else ''}")
    if r.returncode != 0:
        p["failures"] = p.get("failures", 0) + 1
        write_pending(p)
        log("エラー内容: " + (r.stderr.strip().splitlines() or ["なし"])[-1])
        if p["failures"] >= MAX_FAILURES:
            log(f"{MAX_FAILURES}回続けて失敗したため自動の再開を止めました（要確認）")
        return r.returncode
    PENDING.unlink(missing_ok=True)
    log("完了（候補は models/candidate/。差し替えはユーザーの了承後）")
    return 0


def main() -> int:
    # 二重起動の防止（毎月の起動と再開の起動が重なっても、片方だけが動く）
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    fh = LOCK.open("a+")
    fh.seek(0)
    try:
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        return 0
    try:
        return run("--resume" in sys.argv)
    finally:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        fh.close()


if __name__ == "__main__":
    sys.exit(main())
