import json, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
S = "/tmp/claude-0/s/108400165043/scratchpad/"
cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#ec4647"])
TXT, TXT2 = "#191919", "#666666"
models = [("imagenet", "ImageNet ResNet\n(before training)"), ("h1", "GATr H1\nstalled (pyr4–13)"),
          ("f1", "GATr F1\nlearned (pyr3–6, 8)"), ("dit", "DiT s120\nlearned (pyr4–13)")]
D = {k: json.load(open(f"{S}viz/tok_{k}.json"))[k] for k, _ in models}
imgs = []
for shape, i in [("pyr5", 3), ("pyr9", 7), ("pyr13", 11)]:
    with np.load(f"{S}data/ngon/ex/ngon_bottom/test/{shape}.npz") as f:
        imgs.append((shape, f["images"][i]))
plt.rcParams.update({"font.size": 10, "text.color": TXT, "axes.edgecolor": "none"})
fig, ax = plt.subplots(5, 5, figsize=(13, 13.6), gridspec_kw={"hspace": 0.18, "wspace": 0.05})
for a in ax.flat: a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
for j, (shape, im) in enumerate(imgs):
    ax[0, j].imshow(im, cmap="gray"); ax[0, j].set_title(f"input: {shape}", color=TXT)
ax[0, 3].axis("off"); ax[0, 4].axis("off")
ax[0, 3].text(0.0, 0.5, "Each disc = the 368 sphere-cloud points\nseen from the camera (centre = camera axis).\n"
              "Colour = the main direction (PC1) of the\n64 content numbers the encoder gives\neach point. "
              "Same colour scale within\na row.", va="center", ha="left", color=TXT2, fontsize=10)
heads = ["→ tokens for pyr5", "→ tokens for pyr9", "→ tokens for pyr13", "same for every image\n(mean over 80 images)", "image-specific part\n(pyr5 minus mean)"]
for r, (k, label) in enumerate(models, start=1):
    d = D[k]; P = np.array(d["P"]); show = np.array(d["show"]); mean = np.array(d["mean"]); diff = np.array(d["diff"])
    c0 = mean.mean(); maps = [s - c0 for s in show] + [mean - c0, diff[0]]
    v = max(np.abs(m).max() for m in maps[:4])
    for j, m in enumerate(maps):
        ax[r, j].scatter(P[:, 0], P[:, 1], c=m, cmap=cmap, vmin=-v, vmax=v, s=26, linewidths=0)
        ax[r, j].set_xlim(-1.05, 1.05); ax[r, j].set_ylim(-1.05, 1.05)
        if r == 1: ax[r, j].set_title(heads[j], color=TXT, fontsize=10)
    ax[r, 0].set_ylabel(label, color=TXT, fontsize=11)
    ax[r, 4].text(0, -1.25, f"image-dependent share: {d['img_share']:.0%}", ha="center", color=TXT, fontsize=10)
fig.suptitle("What the ResNet hands to the vector field: in the stalled GATr the tokens are the same for every image",
             color=TXT, fontsize=13, y=0.915)
fig.savefig(sys.argv[1], dpi=110, bbox_inches="tight", facecolor="white")
