import numpy as np, matplotlib, sys
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = sys.argv[1]
C = {"fix": "#257de0", "old": "#f47230", "dit": "#00b894", "wd": "#f2a600"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "text.color": TXT, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.edgecolor": "#bbbbbb"})
ns = np.arange(3, 14)
ood = {  # medoid median error (deg), OOD-L, train pyr3,4,5,6,8
 "fix": [0.26,0.41,0.32,0.39,0.57,0.48,0.85,1.98,2.86,5.78,4.56],
 "old": [0.33,0.45,0.48,0.34,5.32,0.47,8.25,13.16,9.34,6.61,7.14],
 "dit": [0.21,0.21,0.22,0.20,0.28,0.27,0.57,2.87,4.53,7.54,7.59],
 "wd":  [0.84,1.18,1.33,1.33,22.28,4.31,7.79,8.04,5.26,9.30,6.09]}
hn = np.arange(4, 14)
hirr = {  # median error, high-irreps bottom, train pyr4..13
 "fix": [22.57,18.66,14.44,13.42,12.61,10.02,9.92,7.45,7.63,7.23],
 "old": [21.85,18.78,14.58,12.74,12.01,9.17,10.05,7.70,7.39,7.05],
 "dit": [0.33,0.23,0.28,0.22,0.31,0.23,0.31,0.29,0.44,0.47],
 "wd":  [0.50,0.58,0.60,1.75,2.94,5.51,8.66,8.08,7.44,7.11]}
lab = {"fix": "GATr-cos + frame_both (fixed encoding)", "old": "GATr-cos, old frame encoding",
       "dit": "DiT-geobias", "wd": "Wigner-D"}
mk = {"fix": "o", "old": "s", "dit": "^", "wd": "D"}
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, n, d, title, trained, wdl, ditl in [
        (axs[0], ns, ood, "OOD-L: trained on pyr3–6, pyr8 (shaded = seen)\nDiT s=30, Wigner-D L=8", {3,4,5,6,8}, "Wigner-D L=8", "DiT-geobias s=30"),
        (axs[1], hn, hirr, "High-irreps: trained on all of pyr4–13\nDiT s=120, Wigner-D L=14", set(range(4,14)), "Wigner-D L=14", "DiT-geobias s=120")]:
    for k in trained: ax.axvspan(k - 0.4, k + 0.4, color="#f3f3f3", zorder=0)
    ax.plot(n, 90 / n, ls="--", color="#999999", lw=1.5, zorder=1)
    ax.text(n[-1] + 0.15, 90 / n[-1], "guessing\nlevel 90/n", color=TXT2, va="center", fontsize=9)
    for k in ["old", "wd", "dit", "fix"]:
        name = lab[k]
        ax.plot(n, d[k], color=C[k], lw=2, marker=mk[k], ms=6, label=name, zorder=3,
                markeredgecolor="white", markeredgewidth=1)
    ax.set_yscale("log"); ax.set_xticks(n); ax.set_xticklabels([f"pyr{i}" for i in n], rotation=45)
    ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title(title, color=TXT, fontsize=11); ax.set_xlim(n[0] - 0.6, n[-1] + 1.4)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("median rotation error (deg, log scale)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="lower center", ncol=4, frameon=False, fontsize=10)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT + "/results_by_order.png", dpi=150, facecolor="white")

fig, ax = plt.subplots(figsize=(6.4, 3.9))
curves = {"dit": ([1,2,4,7,8,10], [11.09,1.55,0.71,0.62,0.42,0.31], "DiT-geobias s=120"),
          "old": ([1,2,4,7,8,10], [11.09,10.96,10.98,10.99,11.01,11.09], "GATr-cos, old encoding"),
          "fix": ([1,2,4,6,8,10], [11.13,10.78,11.14,11.06,11.01,11.05], "GATr-cos + frame_both (H1)")}
for k in ["old", "dit", "fix"]:
    e, v, name = curves[k]
    ax.plot(e, v, color=C[k], lw=2, marker=mk[k], ms=6, label=name, markeredgecolor="white", markeredgewidth=1)
ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("validation median error (deg, all shapes)")
ax.set_title("High-irreps training: DiT leaves the plateau in epoch 2, GATr never", fontsize=11)
ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_xticks(range(1, 11))
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="center right")
fig.tight_layout(); fig.savefig(OUT + "/hirr_training_curves.png", dpi=150, facecolor="white")
