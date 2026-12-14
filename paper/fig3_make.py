import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib import font_manager
for f in ["/usr/share/texmf/fonts/opentype/public/lm/lmroman10-regular.otf","/usr/share/texmf/fonts/opentype/public/lm/lmroman10-bold.otf"]:
    try: font_manager.fontManager.addfont(f)
    except Exception as e: print(e)
names = {f.name for f in font_manager.fontManager.ttflist}
serif = [n for n in ["Latin Modern Roman", "LM Roman 10", "DejaVu Serif"] if n in names]
print("font:", serif[:1])
plt.rcParams.update({"font.family": "serif", "font.serif": serif, "mathtext.fontset": "cm", "font.size": 10, "axes.labelsize": 10,
                     "axes.titlesize": 10, "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#6b6f73", "axes.linewidth": 0.6, "xtick.color": "#3a3d40", "ytick.color": "#3a3d40",
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.labelcolor": "#222"})
C, G, INK, GRID = "#2b6f8f", "#8a8f94", "#222222", "#e4e6e8"
fig, a = plt.subplots(figsize=(4.6, 2.6))
# 2026-11-23: ll43c_hakem_ek (A47) ana tanım üçte birlikleri: +0.35 (0.69) | +1.86 (0.54) | +3.63 (0.75)
lab = ["Mostly arterial\n(10% on connecting road)", "Middle\n(36%)", "Mostly connecting road\n(84%)"]; v = [0.35, 1.86, 3.63]; s = [0.69, 0.54, 0.75]; x = np.arange(3)
a.axhline(0, color="#6b6f73", lw=0.8, zorder=1); a.errorbar(x, v, yerr=1.96 * np.array(s), fmt="o", color=C, ecolor=C, elinewidth=1.4, capsize=0, ms=6, mec="white", mew=0.8, zorder=3)
for xi, vi, t in zip(x, v, ["0.4", "1.9", "3.6"]): a.text(xi + 0.09, vi, t, va="center", fontsize=9, color=INK)
a.set_xticks(x); a.set_xticklabels(lab, fontsize=9); a.set_xlim(-0.5, 2.6); a.set_ylabel("Travel-time gap (%)"); a.set_xlabel("Thirds of villages by share of trip on the village’s connecting road")
a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True); a.tick_params(length=3); a.set_ylim(-1.5, 5.5)
fig.savefig("figs/fig3_connector.pdf", bbox_inches="tight"); fig.savefig("figs/fig3_connector.png", dpi=200, bbox_inches="tight"); plt.close()
