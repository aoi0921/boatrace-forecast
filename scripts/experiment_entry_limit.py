"""実験（2026-12-26）：進入の予測で上がる余地の上限。「本番の進入が事前に完全に分かっていたら」を測る。

**本番の進入（res_course）はレース後に分かる値。ここで作る予測は上限の参考だけで、予測・採用には使わない。**
写しのデータバンクの「展示の進入」を「本番の進入」に置き換え、ほかは experiment_multistage.py の A・B と同じ条件で作り直す。
6艇の本番の進入が1〜6でそろわないレース（欠場・フライングなど）は、展示の進入のまま。

  scripts/experiment_entry_limit.py make   … 置き換えた写しと特徴量を作る
  scripts/experiment_entry_limit.py train  … A・B を種42・1・2で学習（済んだ分は飛ばす）
"""
import ctypes
import shutil
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiment_multistage as E  # noqa: E402

SRC_DB, SRC_K = E.DB_COPY, E.OUT / "k.json"
E.WORK = E.WORK.parent / "entry"
E.DB_COPY = E.WORK / "boatrace_copy.db"
E.OUT = E.OUT.parent / "entry"
E.FEAT_PKL, E.COUNT_PKL, E.POS_PKL = (E.WORK / f for f in ("features.pkl", "counts.pkl", "pos.pkl"))
E.THREADS = 8
E.connect.__defaults__ = (E.DB_COPY,)


def make():
    E.WORK.mkdir(parents=True, exist_ok=True)
    E.OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SRC_DB, E.DB_COPY)
    shutil.copy2(SRC_K, E.OUT / "k.json")        # 平滑化の強さは前と同じ値
    con = sqlite3.connect(E.DB_COPY)
    n = con.execute(
        "update entries set bi_exhibit_course = res_course where race_id in (select race_id from entries "
        "where res_course between 1 and 6 group by race_id having count(distinct res_course) = 6)").rowcount
    con.commit()
    con.close()
    E.log(f"本番の進入に置き換えた：{n // 6:,} レース")
    E.cmd_feat()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)   # 優先度を低めに
    if sys.argv[1:] == ["make"]:
        make()
    elif sys.argv[1:] == ["train"]:
        for s in (42, 1, 2):
            E.cmd_trainA(s)
        for s in (42, 1, 2):
            E.cmd_trainB(s)
    else:
        print(__doc__)
