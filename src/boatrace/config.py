"""プロジェクト全体の設定値（パス・URL・アクセス間隔）。値の直書きはここに集約する。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# GitHub Actions では小さな作業用フォルダを使うため、環境変数で差し替えられるようにする
DATA_DIR = Path(os.environ.get("BOATRACE_DATA_DIR", ROOT / "data"))
MODEL_DIR = ROOT / "models"                 # 学習済みモデル（リポジトリに含める）
SITE_DIR = ROOT / "site"                    # 公開する静的サイト
STATE_DIR = ROOT / "state"                  # 自動更新の記録（予測の答え合わせ）
MANUAL_INPUT_PATH = ROOT / "manual_input.csv"
TIMEZONE = "Asia/Tokyo"
RAW_DIR = DATA_DIR / "raw"          # 取得した生ファイル（再取得を避けるキャッシュ）
DB_PATH = DATA_DIR / "boatrace.db"
SCHEMA_PATH = Path(__file__).with_name("schema.sql")

# 公式の一括ダウンロード（優先して使う）
RESULT_LZH_URL = "https://www1.mbrace.or.jp/od2/K/{yyyymm}/k{yymmdd}.lzh"    # 競走成績
PROGRAM_LZH_URL = "https://www1.mbrace.or.jp/od2/B/{yyyymm}/b{yymmdd}.lzh"   # 番組表
RACER_PERIOD_URL = "https://www.boatrace.jp/static_extra/pc_static/download/data/kibetsu/fan{yymm}.lzh"  # 期別成績

# 一括ダウンロードに無い項目（チルト・部品交換・気温・水温・グレード）だけはWebページから取得
RESULT_URL = "https://www.boatrace.jp/owpc/pc/race/raceresult?rno={rno}&jcd={jcd:02d}&hd={yyyymmdd}"
RESULT_WAIT_MIN = 15        # 締切からこの分数が過ぎたら結果ページを取りに行く（結果の掲載待ち）
RESULT_MAX_PER_RUN = 40     # 1回の実行で取りに行く結果ページの上限（PCが止まっていた後の取り戻しでも負荷を抑える）
BEFOREINFO_URL = "https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={rno}&jcd={jcd:02d}&hd={yyyymmdd}"

# 公式サイトに負荷をかけないためのアクセス間隔（秒）。CLAUDE.md「数秒空ける」
REQUEST_INTERVAL_SEC = 3.0
REQUEST_TIMEOUT_SEC = 30
MAX_RETRIES = 3
SERVER_ERROR_BACKOFF_SEC = 60          # 5xx のときは長めに待ってから再試行
RESTRICTED_PAUSE_SEC = 6 * 60 * 60     # 403/429 を受けたら6時間休止（それ以上は無理に取りに行かない）
NETWORK_ERROR_PAUSE_SEC = 10 * 60      # 通信断（スリープ復帰直後など）のときの待機

# 3年分の取得目標（直近1年＝検証、それ以前＝学習）
FULL_START = "2023-11-07"
FULL_END = "2026-11-06"
# 時系列分割：直近1年を検証、それより前を学習（ランダム分割は禁止）
TRAIN_END = "2025-11-06"
VALID_START = "2025-11-07"
# 期間をカバーする選手期別成績（available_from が期間開始以前のものから最新まで）
FULL_PERIODS = ["2304", "2310", "2404", "2410", "2504", "2510", "2604"]
DONE_FLAG = DATA_DIR / "FETCH_DONE.json"   # 完了時に作る目印（Claude の再接続が確認する）
LOCK_PATH = DATA_DIR / "fetch.lock"        # 二重起動防止（同時に2本動くと負荷が倍になるため）
LOG_DIR = DATA_DIR / "logs"
# 当日の直前情報：締切の何分前〜何分後のレースを取りに行くか（展示が出たら予測を更新）
LIVE_WINDOW_BEFORE_MIN = 60
LIVE_WINDOW_AFTER_MIN = 10
LIVE_ROLLING_DAYS = 30                      # サイトに出す「最近の答え合わせ」の日数
USER_AGENT ="Mozilla/5.0 (personal data-analysis study; low-frequency access)"

FILE_ENCODING = "cp932"  # 公式テキストは Shift_JIS(CP932)

# 場コード → 場名（公式の場コード 01〜24）
VENUES = {
    1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖",
    7: "蒲郡", 8: "常滑", 9: "津", 10: "三国", 11: "びわこ", 12: "住之江",
    13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島", 17: "宮島", 18: "徳山",
    19: "下関", 20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村",
}
