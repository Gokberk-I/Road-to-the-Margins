"""ll51 — CHP payına göre süre farkı, Alevi ve Alevi olmayan köyler iki seri (§4.3 şekli; fig_chp_profile'ın yerine).
Tek regresyon: tüm dilim kuklaları birlikte; referans Alevi olmayan CHP<10; ilçe FE + LL; ilçe-küme SE. Noktalar dilimin ort. CHP payında.
Kullanım: LL_ORNEKLEM=A MPLCONFIGDIR=/tmp/mpl PYTHONPATH=/tmp/pylib python3 ll51_chp_iki_seri.py <repo> > A/ll51_chp_iki_seri_A.txt"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, '.')
from ll_ortak import *
d = yukle(sys.argv[1]); d["y"] = 100 * d.ly
D = d.dropna(subset=["chp11"]).copy().reset_index(drop=True)
BN = [(10, 20), (20, 30), (30, 40), (40, 50), (50, 70), (70, 101)]
BA = [(0, 30), (30, 50), (50, 70), (70, 80), (80, 90), (90, 101)]
cols, meta = [], []
for g, bins in [(0, BN), (1, BA)]:
    for lo, hi in bins:
        c = f"g{g}_{lo}"; D[c] = ((D.alevi == g) & (D.chp11 >= lo) & (D.chp11 < hi)).astype(float); cols.append(c)
        m = D[c] == 1; meta.append((g, lo, hi, int(m.sum()), D[m].chp11.mean()))
b, V = feV(D, cols + LL, "y")
ref = D[(D.alevi == 0) & (D.chp11 < 10)]
print(f"N={len(D)} | referans Alevi olmayan CHP<10: {len(ref)} köy, ort. CHP {ref.chp11.mean():.1f}")
rows = []
for i, (g, lo, hi, n, mu) in enumerate(meta):
    se = float(np.sqrt(V[i, i])); rows.append((g, lo, hi, n, mu, b[i], se))
    print(f"{'Alevi' if g else 'Alevi olmayan'} CHP {lo}-{min(hi,100)}: {n} köy, ort. CHP {mu:.1f} | {b[i]:+.2f} (SE {se:.2f}, p={pz(b[i], se):.3f})")
i, j = cols.index("g1_50"), cols.index("g0_50"); c, se, p = fark(b, V, i, j, k=1); print(f"CHP 50-70 bandı: Alevi − Alevi olmayan {c:+.2f} (SE {se:.2f}, p={p:.3f})")
i, j = cols.index("g1_90"), cols.index("g1_50"); c, se, p = fark(b, V, i, j, k=1); print(f"Alevi 90+ − Alevi 50-70: {c:+.2f} (SE {se:.2f}, p={p:.3f})")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
names = {f.name for f in font_manager.fontManager.ttflist}
serif = [n for n in ["Latin Modern Roman", "LM Roman 10", "DejaVu Serif"] if n in names]
plt.rcParams.update({"font.family": "serif", "font.serif": serif, "mathtext.fontset": "cm", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#6b6f73", "axes.linewidth": 0.6, "xtick.color": "#3a3d40", "ytick.color": "#3a3d40", "axes.labelcolor": "#222", "legend.fontsize": 9})
C, G, INK, GRID = "#2b6f8f", "#8a8f94", "#222222", "#e4e6e8"
fig, a = plt.subplots(figsize=(5.4, 3.0))
a.axhline(0, color="#6b6f73", lw=0.8, zorder=1)
a.plot(ref.chp11.mean(), 0, "o", mfc="white", color=G, ms=6, zorder=3)
for g, col, lab, dx in [(0, G, "Non-Alevi villages", -0.8), (1, C, "Alevi villages", 0.8)]:
    R = [r for r in rows if r[0] == g]
    x = np.array([r[4] for r in R]) + dx; v = np.array([r[5] for r in R]); s = np.array([r[6] for r in R])
    a.errorbar(x, v, yerr=1.96 * s, fmt="o", color=col, ecolor=col, elinewidth=1.3, capsize=0, ms=5.5, mec="white", mew=0.8, zorder=3, label=lab)
    for xi, vi, si, r in zip(x, v, s, R): a.text(xi, vi - 1.96 * si - 0.35, f"{r[3]}", ha="center", va="top", fontsize=7, color=col, bbox=dict(fc="white", ec="none", pad=0.3), zorder=4)
a.set_xlim(-3, 103); a.set_ylim(-6.5, 6.5); a.set_xticks([0, 20, 40, 60, 80, 100])
a.set_xlabel("CHP vote share in 2011 (%), mean within band"); a.set_ylabel("Travel-time gap (%)")
a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True); a.tick_params(length=3)
a.legend(frameon=False, loc="upper left")
out = os.path.join(sys.argv[1], "paper/figs/fig_chp_groups")
fig.savefig(out + ".pdf", bbox_inches="tight"); fig.savefig(out + ".png", dpi=200, bbox_inches="tight"); plt.close(); print("şekil:", out + ".{pdf,png}")
