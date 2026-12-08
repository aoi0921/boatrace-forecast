"""月1回の学び直し（タスク スケジューラから毎月1日の夜に起動。画面なし）。

1. 直近 BACKFILL_DAYS 日で、競走成績が入っていない日の番組表・競走成績を一括ダウンロードから取り込む
   （PCを起動していなかった日の穴埋め）
2. 同じ期間で、直前情報（展示・チルトなど）が未取得のレースを3秒間隔で取りに行く
3. scripts/retrain.py で候補を作る（本番は差し替えない。結果は data/logs/retrain_YYYYMMDD.md）

自動更新（7〜23時）と同時に公式サイトへアクセスしないよう、23時台以降に動かす。
実行中は Windows にスリープしないよう要求する（設定は変えない。終了で自動解除）。
"""
import ctypes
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
LOG = config.DATA_DIR / "logs" / "monthly_retrain.log"
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def main() -> int:
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    today = date.today()
    start, end = today - timedelta(days=BACKFILL_DAYS), today - timedelta(days=1)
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
    except AccessRestricted as e:
        log(f"アクセス制限の合図のため取得を中止（学び直しは手元のデータで続行）: {e}")
    except Exception:
        log("取得でエラー: " + traceback.format_exc().strip().splitlines()[-1])
    finally:
        con.close()
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "retrain.py")], cwd=ROOT, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    last = [x for x in r.stdout.splitlines() if x.startswith("**")]
    log(f"学び直し 終了コード {r.returncode}: {last[-1] if last else ''}")
    if r.returncode != 0:
        log("エラー内容: " + (r.stderr.strip().splitlines() or ["なし"])[-1])
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
