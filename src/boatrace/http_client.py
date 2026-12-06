"""公式サイトへの丁寧なアクセス（間隔を空ける・キャッシュ済みなら再取得しない）。"""
import time
from pathlib import Path

import requests

from . import config

class AccessRestricted(Exception):
    """サーバーが 403/429 を返した（アクセスを控えるべき状態）。"""


_last_request_at = 0.0
_session = requests.Session()
_session.headers["User-Agent"] = config.USER_AGENT


def _wait_interval() -> None:
    """前回アクセスから REQUEST_INTERVAL_SEC 経つまで待つ。"""
    global _last_request_at
    wait = config.REQUEST_INTERVAL_SEC - (time.monotonic() - _last_request_at)
    if wait > 0:
        time.sleep(wait)
    _last_request_at = time.monotonic()


def fetch_to_file(url: str, dest: Path) -> bool:
    """URLを dest に保存する。既に保存済みなら通信しない。404は False（開催なし等）。"""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, config.MAX_RETRIES + 1):
        _wait_interval()
        try:
            res = _session.get(url, timeout=config.REQUEST_TIMEOUT_SEC)
        except requests.RequestException:
            if attempt == config.MAX_RETRIES:
                raise
            time.sleep(config.REQUEST_INTERVAL_SEC * attempt)
            continue
        if res.status_code == 404:
            return False
        if res.status_code in (403, 429):
            # アクセス制限の合図。相手の意思を尊重し、続行せず上位で長時間休止させる
            raise AccessRestricted(f"{res.status_code} {url}")
        if res.status_code >= 500 and attempt < config.MAX_RETRIES:
            time.sleep(config.SERVER_ERROR_BACKOFF_SEC * attempt)
            continue
        res.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(res.content)
        tmp.replace(dest)
        return True
    return False
