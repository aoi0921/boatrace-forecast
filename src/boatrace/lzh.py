"""LZH（日本で古くから使われる圧縮形式）の展開。

Windows 標準の tar.exe（bsdtar / libarchive）が LZH を読めるため、それを使う。
GitHub Actions(Ubuntu) では `libarchive-tools` の bsdtar を使う想定。
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

# Windows でだけ有効な「窓を作らない」指定（他OSでは 0 = 指定なし）
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

def _tar_command() -> str:
    for cand in (r"C:\Windows\System32\tar.exe", "bsdtar"):
        if Path(cand).exists() or shutil.which(cand):
            return cand
    raise RuntimeError("LZHを展開できる bsdtar が見つかりません")


def read_single_text(lzh_path: Path) -> bytes:
    """1ファイルだけ入ったLZHを展開し、中身のバイト列を返す。"""
    with tempfile.TemporaryDirectory() as tmp:
        # 画面なしで実行中に tar（コンソールアプリ）を呼ぶと、そのたびに黒い窓が一瞬開いて
        # 入力を奪ってしまう。CREATE_NO_WINDOW で窓を出さずに実行する。
        subprocess.run([_tar_command(), "-xf", str(lzh_path), "-C", tmp], check=True,
                       capture_output=True, creationflags=NO_WINDOW)
        files = [p for p in Path(tmp).rglob("*") if p.is_file()]
        if len(files) != 1:
            raise ValueError(f"{lzh_path}: 想定外のファイル数 {len(files)}")
        return files[0].read_bytes()
