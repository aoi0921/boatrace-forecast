"""毎日の自動更新（GitHub Actions から15分おきに実行。何度実行しても同じ結果になる）。

1回の実行でやること:
  1. 過去14日の予測の答え合わせ：競走成績(K)を取り込み、state/track.csv を更新（未記録の日だけ）
  2. 当日の番組表(B)と期別成績を取り込む（取得済みなら通信しない）
  3. 締切が近く、まだ展示が入っていないレースの直前情報を取り直す。締切から少し経ったレースの結果ページを取る
  4. manual_input.csv の当日分を反映
  5. 当日の全レースを予測し、site/data/<日付>.json と index.json を書き出す

例: uv run python scripts/daily_update.py            （今の時刻で実行）
    uv run python scripts/daily_update.py --now "2026-12-06 10:30"   （時刻を指定して試す）
"""
import argparse
import os
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boatrace import config, db, growth, live, manual_input, pipeline, predict, racer_stats, reflection, roughness, tide_info, sitegen, tracking  # noqa: E402
from boatrace.http_client import AccessRestricted  # noqa: E402

# このPCだけの追加処理（scripts/local_hooks.py があれば使う。無ければ何もしない）
try:
    import local_hooks  # noqa: E402
except ImportError:
    local_hooks = None

RESULT_LOOKBACK_DAYS = 14  # PCを起動しない日が続いても、起動時に14日前までの答え合わせをまとめて取り込む
KEEP_RAW_DAYS = 7         # 作業用フォルダの生ファイルを残す日数（キャッシュを大きくしない）


def prune_work_dir(today) -> None:
    """GitHub Actions の作業用フォルダだけ、古い生ファイルを消す（手元の研究用データには触らない）。"""
    if "BOATRACE_DATA_DIR" not in os.environ:
        return
    cutoff = (today - timedelta(days=KEEP_RAW_DAYS)).strftime("%Y%m%d")
    for d in (config.RAW_DIR / "beforeinfo").glob("????????"):
        if d.name < cutoff:
            shutil.rmtree(d)
    for f in list((config.RAW_DIR / "B").glob("b*.lzh")) + list((config.RAW_DIR / "K").glob("k*.lzh")):
        if "20" + f.stem[1:] < cutoff:
            f.unlink()


def update_reflection(con, day: str) -> None:
    """予想AIの反省ノート：答え合わせした日の記録を足し、集計を書き出す。失敗しても予測の更新は止めない。"""
    try:
        n = reflection.record_range(con, day, day)
        reflection.write_summary()
        print(f"反省ノート {day}: {n}レースを記録")
    except Exception as e:  # noqa: BLE001
        print(f"::warning::反省ノートの更新に失敗: {e}")
    # 成長記録：月ごとの反省の控え（その月の初回だけ）と、月ごとの当たり具合の推移
    try:
        if growth.note_reflection(day):
            print(f"成長記録: {day[:7]} の反省ノートを控えました")
        growth.write()
    except Exception as e:  # noqa: BLE001
        print(f"::warning::成長記録の更新に失敗: {e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--now", help="日本時間 'YYYY-MM-DD HH:MM'（試験用）")
    ap.add_argument("--skip-beforeinfo", action="store_true", help="直前情報を取らない（試験用）")
    args = ap.parse_args()
    tz = ZoneInfo(config.TIMEZONE)
    now = datetime.strptime(args.now, "%Y-%m-%d %H:%M").replace(tzinfo=tz) if args.now else datetime.now(tz)
    today = now.date()
    con = db.connect()
    meta, _ = predict.load_models()

    try:
        # 1) 答え合わせ（14日前までのうち、予測を出していて未記録の日）
        done = tracking.recorded_days()
        for back in range(1, RESULT_LOOKBACK_DAYS + 1):
            d = today - timedelta(days=back)
            if d.isoformat() in done or not (config.SITE_DIR / "data" / f"{d}.json").exists():
                continue
            if pipeline.load_result(con, d):
                print(f"答え合わせ {d}: {tracking.record_day(con, d.isoformat())}レース"
                      f"（結果を書き足し {sitegen.attach_results(con, d.isoformat())}レース）")
                update_reflection(con, d.isoformat())

        # 2) 当日の番組表と期別成績
        live.ensure_racer_periods(con, today)
        if not pipeline.load_program(con, today):
            print(f"{today}: 番組表がまだ公開されていないか、開催がありません")
            sitegen.write_index(meta)
            return 0

        # 3) 締切が近いレースの直前情報
        if not args.skip_beforeinfo:
            print(f"直前情報を更新: {live.refresh_beforeinfo(con, today, now)}レース")
            print(f"結果を取得: {live.refresh_results(con, today, now)}レース")
            if local_hooks:  # このPCだけの追加の取得（あれば）
                local_hooks.fetch(con, today, now)
    except AccessRestricted as e:
        # 403/429 はアクセスを控える合図。この回は取得をやめ、手元のデータだけで予測を出す
        print(f"アクセス制限の合図を受けたため取得を中止: {e}")

    # 4) 手入力の反映
    manual = manual_input.apply(con, today.isoformat())
    for err in manual.errors:
        print(f"::warning::{err}")
    if manual.applied:
        print(f"manual_input.csv: {manual.applied}件を反映")

    # 5) 予測と書き出し（番組表を取り込めていない日は予測しない。取得が拒否された回など）
    has_program = con.execute("SELECT 1 FROM races WHERE race_date=? LIMIT 1", (today.isoformat(),)).fetchone()
    table: list = []  # 予測に使った特徴量の表（荒れ度の計算で使い回す）
    races = predict.predict_day(con, today.isoformat(), manual.scratched, keep=table) if has_program else []
    if races:
        sitegen.write_day(today.isoformat(), races, meta, sitegen.racers(con, today.isoformat()),
                          sitegen.deadlines(con, today.isoformat()), now.strftime("%H:%M"))
        sitegen.attach_live_results(con, today.isoformat())
        print(f"予測を書き出し: {len(races)}レース（展示反映 {sum(r['has_exhibition'] for r in races)}）")
        # 荒れ度の「1コースが逃げない確率」と理由（予測の数字は変えない）
        try:
            n = roughness.write_day(con, today.isoformat(), table[0], races, sitegen.deadlines(con, today.isoformat()), now.strftime("%H:%M"))
            print(f"荒れ度を書き出し: {n}レース")
        except Exception as e:  # noqa: BLE001
            print(f"::warning::荒れ度の書き出しに失敗: {e}")
        # 選手の成績（選手名をタップすると開く欄。1日1回、出走表が変わったときだけ作り直す）
        try:
            if racer_stats.write(con, today.isoformat()):
                print("選手の成績を書き出し")
        except Exception as e:  # noqa: BLE001
            print(f"::warning::選手の成績の書き出しに失敗: {e}")
        # 大村の潮（参考情報。予測には使わない。気象庁の推算潮位から計算）
        try:
            if tide_info.attach(con, today.isoformat()):
                print("大村の潮を書き足し")
        except Exception as e:  # noqa: BLE001
            print(f"::warning::大村の潮の書き足しに失敗: {e}")
        if local_hooks:  # このPCだけの追加の書き出し（あれば）
            try:
                local_hooks.after_build(con, today.isoformat())
            except Exception as e:  # noqa: BLE001
                print(f"::warning::追加の書き出しに失敗: {e}")
    sitegen.write_index(meta)
    prune_work_dir(today)
    return 0


if __name__ == "__main__":
    sys.exit(main())
