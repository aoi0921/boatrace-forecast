// 実験用（2026-12-22）：展開モデル（LightGBM の木）を、同じレースで ST だけを変えて何度も計算し、ソフトマックスの平均を返す。
// scripts/experiment_sim_fast.py が Windows 付属の C# コンパイラで作って呼ぶ。本番からは使わない。
// 行・木ごとに、ST に関係ない分岐を先にたどって「ST の分岐だけの小さな木」にし、それを回数ぶんたどる。
// ST の列が空（NaN）かどうかは艇の位置だけで決まり、回によって変わらないので、空の行き先も先に決めておく。
using System;
using System.IO;
using System.Threading.Tasks;

unsafe class P {
    static int nT, nS, nF; static int[] root, feat, left, right, flag, catOff, catLen; static double[] thr, val; static uint[] bits;
    static BinaryReader r;
    static int[] RI(int n) { var a = new int[n]; Buffer.BlockCopy(r.ReadBytes(n * 4), 0, a, 0, n * 4); return a; }
    static uint[] RU(int n) { var a = new uint[n]; Buffer.BlockCopy(r.ReadBytes(n * 4), 0, a, 0, n * 4); return a; }
    static double[] RD(int n) { var a = new double[n]; Buffer.BlockCopy(r.ReadBytes(n * 8), 0, a, 0, n * 8); return a; }
    static float[] RF(int n) { var a = new float[n]; Buffer.BlockCopy(r.ReadBytes(n * 4), 0, a, 0, n * 4); return a; }

    class W { public int[] f = new int[64], l = new int[64], rr = new int[64]; public double[] t = new double[64]; public int n; public double[] s; }

    static bool GoLeft(int nd, float v) {
        if ((flag[nd] & 1) != 0) {                          // カテゴリ
            if (float.IsNaN(v) || v < 0) return false;
            int c = (int)v, w = c >> 5;
            return w < catLen[nd] && ((bits[catOff[nd] + w] >> (c & 31)) & 1) != 0;
        }
        if (float.IsNaN(v)) return (flag[nd] & 2) != 0;
        return (double)v <= thr[nd];
    }
    // 節 nd（負なら葉）から、ST の分岐だけの木を作る。戻り値：小さな木の番号、または ~葉
    static int Build(W w, int nd, float* M, float* F) {
        while (nd >= 0) {
            int f = feat[nd];
            float v = f < nS ? M[f] : F[f - nS];
            if (f < nS || float.IsNaN(v)) { nd = GoLeft(nd, v) ? left[nd] : right[nd]; continue; }
            int k = w.n++;
            w.f[k] = f - nS; w.t[k] = thr[nd];
            int a = Build(w, left[nd], M, F), b = Build(w, right[nd], M, F);
            w.l[k] = a; w.rr[k] = b;
            return k;
        }
        return nd;
    }
    static void Main(string[] a) {
        int threads = int.Parse(a[0]);
        r = new BinaryReader(new BufferedStream(Console.OpenStandardInput(), 1 << 20));
        var o = new BufferedStream(Console.OpenStandardOutput(), 1 << 20);
        nT = r.ReadInt32(); nS = r.ReadInt32(); nF = r.ReadInt32();
        int nn = r.ReadInt32(), nl = r.ReadInt32(), nb = r.ReadInt32();
        root = RI(nT); feat = RI(nn); left = RI(nn); right = RI(nn); flag = RI(nn); catOff = RI(nn); catLen = RI(nn);
        thr = RD(nn); val = RD(nl); bits = RU(nb);
        while (true) {
            int nR = r.ReadInt32(); if (nR == 0) break;
            int N = r.ReadInt32(), rows = r.ReadInt32();
            int[] start = RI(nR + 1), boat = RI(rows);
            float[] M = RF(rows * nS);
            float[][] F = new float[nR][];
            for (int q = 0; q < nR; q++) F[q] = RF(6 * N * nF);          // (艇, 回, 列)
            double[] wt = RD(nR * N), res = new double[rows];
            Parallel.For(0, nR, new ParallelOptions { MaxDegreeOfParallelism = threads }, () => new W { s = new double[32 * N] }, (q, st, w) => {
                int s0 = start[q], k = start[q + 1] - s0;
                fixed (float* mp = M) fixed (float* fp = F[q]) fixed (double* s = w.s) fixed (double* vp = val)
                fixed (int* rf = w.f) fixed (int* rl = w.l) fixed (int* rr = w.rr) fixed (double* rt = w.t) {
                    for (int i = 0; i < k; i++) {
                        float* m = mp + (long)(s0 + i) * nS; float* f0 = fp + (long)boat[s0 + i] * N * nF;
                        double c = 0; double* si = s + i * N;
                        for (int d = 0; d < N; d++) si[d] = 0;
                        for (int t = 0; t < nT; t++) {
                            w.n = 0;
                            int e = Build(w, root[t], m, f0);
                            if (e < 0) { c += vp[~e]; continue; }
                            float* f = f0;
                            if (w.n == 1) {
                                int j = rf[0]; double th = rt[0], va = vp[~rl[0]], vb = vp[~rr[0]];
                                for (int d = 0; d < N; d++, f += nF) si[d] += f[j] <= th ? va : vb;
                            } else for (int d = 0; d < N; d++, f += nF) {
                                int x = 0;
                                do x = f[rf[x]] <= rt[x] ? rl[x] : rr[x]; while (x >= 0);
                                si[d] += vp[~x];
                            }
                        }
                        for (int d = 0; d < N; d++) si[d] += c;
                    }
                    for (int d = 0; d < N; d++) {
                        double mx = double.NegativeInfinity, z = 0;
                        for (int i = 0; i < k; i++) mx = Math.Max(mx, s[i * N + d]);
                        for (int i = 0; i < k; i++) { double v = Math.Exp(s[i * N + d] - mx); s[i * N + d] = v; z += v; }
                        double g = wt[q * N + d] / z;
                        for (int i = 0; i < k; i++) res[s0 + i] += s[i * N + d] * g;
                    }
                }
                return w;
            }, w => { });
            var b = new byte[rows * 8]; Buffer.BlockCopy(res, 0, b, 0, b.Length);
            o.Write(b, 0, b.Length); o.Flush();
        }
    }
}
