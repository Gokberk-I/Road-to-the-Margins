import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib import font_manager
names = {f.name for f in font_manager.fontManager.ttflist}
serif = [n for n in ["Latin Modern Roman", "LM Roman 10", "DejaVu Serif"] if n in names]
plt.rcParams.update({"font.family": "serif", "font.serif": serif, "mathtext.fontset": "cm", "font.size": 10, "axes.labelsize": 10,
                     "axes.titlesize": 10, "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#6b6f73", "axes.linewidth": 0.6, "xtick.color": "#3a3d40", "ytick.color": "#3a3d40",
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.labelcolor": "#222"})
print("font:", serif[:1])
C, G, INK, GRID = "#2b6f8f", "#8a8f94", "#222222", "#e4e6e8"
bands = ["0–1", "1–2", "2–3", "3–5", "5–10", "10–20", ">20"]
alevi = [69.3, 72.7, 72.2, 73.7, 79.3, 87.6, 90.1]; other = [88.0, 90.1, 90.3, 91.0, 92.4, 91.1, 89.6]
diff = [-13.0, -12.5, -13.0, -9.8, -6.6, -1.7, -1.7]; se = [2.7, 2.6, 2.6, 2.5, 2.8, 1.7, 1.5]
x = np.arange(len(bands))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.9, 2.8), gridspec_kw={"wspace": 0.38})
a1.plot(x, other, color=G, lw=2, marker="o", ms=5, mec="white", mew=0.8, zorder=3); a1.plot(x, alevi, color=C, lw=2, marker="o", ms=5, mec="white", mew=0.8, zorder=3)
a1.text(x[1] + 0.1, other[1] + 2.2, "Other villages", color=INK, fontsize=9, ha="left"); a1.text(x[1] + 0.1, alevi[1] - 5.5, "Alevi villages", color=INK, fontsize=9, ha="left")
a1.set_ylim(60, 100); a1.set_ylabel("Paved share of village road (%)"); a1.set_title("(a) Raw shares", loc="left")
a2.axhline(0, color="#6b6f73", lw=0.8, zorder=1)
a2.errorbar(x, diff, yerr=1.96 * np.array(se), fmt="o", color=C, ecolor=C, elinewidth=1.4, capsize=0, ms=5, mec="white", mew=0.8, zorder=3)
a2.set_ylim(-20, 4); a2.set_ylabel("Alevi difference (points)"); a2.set_title("(b) Within districts, with controls", loc="left")
for a in (a1, a2):
    a.set_xticks(x); a.set_xticklabels(bands, fontsize=8); a.set_xlabel("Distance along route from village (km)"); a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True); a.tick_params(length=3)
fig.savefig("figs/fig2_asphalt_profile.pdf", bbox_inches="tight"); fig.savefig("figs/fig2_asphalt_profile.png", dpi=200, bbox_inches="tight"); plt.close()
fig, a = plt.subplots(figsize=(4.2, 2.6))
lab = ["Mostly arterial\n(10% connector)", "Middle\n(36%)", "Mostly connector\n(84%)"]; v = [0.35, 1.85, 3.65]; s = [0.69, 0.54, 0.75]; x = np.arange(3)
a.axhline(0, color="#6b6f73", lw=0.8, zorder=1); a.errorbar(x, v, yerr=1.96 * np.array(s), fmt="o", color=C, ecolor=C, elinewidth=1.4, capsize=0, ms=6, mec="white", mew=0.8, zorder=3)
for xi, vi, t in zip(x, v, ["0.4", "1.9", "3.7"]): a.text(xi + 0.09, vi, t, va="center", fontsize=9, color=INK)
a.set_xticks(x); a.set_xticklabels(lab); a.set_xlim(-0.5, 2.6); a.set_ylabel("Travel-time gap (%)"); a.set_xlabel("Thirds of villages by share of trip on the village connector")
a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True); a.tick_params(length=3); a.set_ylim(-1.5, 5.5)
fig.savefig("figs/fig3_connector.pdf", bbox_inches="tight"); fig.savefig("figs/fig3_connector.png", dpi=200, bbox_inches="tight"); plt.close()
