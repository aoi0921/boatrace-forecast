"""固定長テキスト（Shift_JIS）を扱う共通関数。"""
import re
import unicodedata

from .config import FILE_ENCODING


def norm(s: str) -> str:
    """全角英数を半角にし、空白を1つにまとめる（NFKC正規化）。"""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip()


def field(line: bytes, start: int, end: int) -> str:
    """バイト位置で切り出して文字列にする（固定長はバイト単位で定義されている）。"""
    return line[start:end].decode(FILE_ENCODING, errors="replace").replace("　", " ").strip()


def to_float(s: str):
    s = s.strip()
    try:
        return float(s)
    except ValueError:
        return None


def to_int(s: str):
    s = s.strip()
    return int(s) if s.isdigit() else None


def split_venue_blocks(raw: bytes, begin_tag: bytes, end_tag: bytes):
    """ファイル全体を場ごとのブロック（場コード, 行リスト）に分ける。"""
    lines = raw.split(b"\r\n") if b"\r\n" in raw else raw.split(b"\n")
    block, code = None, None
    for line in lines:
        if len(line) >= 6 and line[2:6] == begin_tag:
            code, block = int(line[:2]), []
        elif len(line) >= 6 and line[2:6] == end_tag:
            if block is not None:
                yield code, block
            block, code = None, None
        elif block is not None:
            block.append(line)
