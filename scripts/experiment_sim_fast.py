"""実験用（2026-12-22）：scripts/experiment_sim_fast.cs を Windows 付属の C# コンパイラで作り、案C のシミュレーションを速く計算する。
simulation.simulate_joint と同じ値を返す（experiment_sim_check.py が numpy 版で作り直して照合する）。
"""
import struct
import subprocess
from pathlib import Path

import numpy as np

from boatrace import multistage as MS, simulation as SM

CSC = Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe")
SRC = Path(__file__).with_name("experiment_sim_fast.cs")


def build(work: Path) -> Path:
    exe = work / "simfast.exe"
    if not exe.exists() or exe.stat().st_mtime < SRC.stat().st_mtime:
        r = subprocess.run([str(CSC), "/nologo", "/optimize+", "/unsafe", "/platform:x64", "/utf8output", f"/out:{exe}", str(SRC)],
                           capture_output=True)
        if r.returncode:
            raise RuntimeError(r.stdout.decode("utf-8", "replace"))
    return exe


def model_bytes(model, n_static: int, n_st: int) -> bytes:
    feat, left, right, flag, co, cl, thr, val, bits, root = ([] for _ in range(10))

    def walk(nd):
        if "split_feature" not in nd:
            val.append(nd["leaf_value"])
            return ~(len(val) - 1)
        i = len(feat)
        for v in (feat, left, right, flag, co, cl, thr):
            v.append(0)
        feat[i] = nd["split_feature"]
        if nd["decision_type"] == "==":
            s = [int(x) for x in str(nd["threshold"]).split("||")]
            words = [0] * (max(s) // 32 + 1)
            for x in s:
                words[x // 32] |= 1 << (x % 32)
            flag[i], co[i], cl[i] = 1, len(bits), len(words)
            bits.extend(words)
        else:
            assert nd["missing_type"] in ("None", "NaN")
            thr[i] = float(nd["threshold"])
            flag[i] = 2 * int(nd["default_left"] if nd["missing_type"] == "NaN" else 0.0 <= thr[i])
        left[i], right[i] = walk(nd["left_child"]), walk(nd["right_child"])
        return i
    for t in model.dump_model()["tree_info"]:
        root.append(walk(t["tree_structure"]))
    head = struct.pack("<6i", len(root), n_static, n_st, len(feat), len(val), len(bits))
    ints = b"".join(np.array(v, "<i4").tobytes() for v in (root, feat, left, right, flag, co, cl))
    return head + ints + np.array(thr, "<f8").tobytes() + np.array(val, "<f8").tobytes() + np.array(bits, "<u4").tobytes()


def simulate_joint(model, R, race_ids, m, s, wbin, donors, n_draw, work: Path, threads=11, floor=None, progress=None, chunk=500):
    out = np.zeros((R.n, 6, MS.NT), np.float32)
    od = SM.position_order(R.course)
    mp, sp, inv = SM.to_pos(m, od), SM.to_pos(s, od), np.argsort(od, 1)
    ns = len(R.feats) + len(MS.JOINT_COLS)
    pr = subprocess.Popen([str(build(work)), str(threads)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    pr.stdin.write(model_bytes(model, ns, len(SM.ST_COLS)))
    for a in range(0, R.n, chunk):
        ix = np.arange(a, min(a + chunk, R.n))
        n = len(ix)
        ST, W = SM.draw_st(race_ids[ix], mp[ix], sp[ix], wbin[ix], donors, n_draw)
        if floor is not None:
            ST = np.maximum(ST, floor)
        F = SM.st_features(ST.reshape(-1, 6)).reshape(n, n_draw, 6, -1)
        F = F[np.arange(n)[:, None], :, inv[ix]]                       # (レース, 艇, 回, 列)
        M, r, b, t, sizes = MS.joint_matrix(R.subset(ix))
        pr.stdin.write(struct.pack("<3i", n, n_draw, len(M)))
        for v in (np.concatenate([[0], np.cumsum(sizes)]).astype("<i4"), b.astype("<i4"), M, np.ascontiguousarray(F), W):
            pr.stdin.write(v.tobytes())
        pr.stdin.flush()
        out[ix[r], b, t] = np.frombuffer(pr.stdout.read(len(M) * 8), "<f8")
        if progress and (a // chunk) % 20 == 19:
            progress(a + n, R.n)
    pr.stdin.write(struct.pack("<i", 0))
    pr.stdin.close()
    assert pr.wait() == 0
    return out
