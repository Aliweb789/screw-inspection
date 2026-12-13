"""Collect results/runs/{abl_*,patchcore_s256_L23_c0.1_seed0}/metrics.json -> results/ablations.csv + plots."""
import json, re, csv
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results/runs"); rows = {}
for d in sorted(R.glob("abl_*")) + [R / "patchcore_s256_L23_c0.1_seed0"]:
    if (d / "metrics.json").exists():
        m = json.load(open(d / "metrics.json")); c = json.load(open(d / "config.json")); rows[d.name] = (c, m)
base = "patchcore_s256_L23_c0.1_seed0"
fields = ["run", "group", "image_auroc", "pixel_auroc", "pro", "bank_patches", "bank_mb", "seconds_fit", "ms_per_image_inference", "n_fit", "grid"]
def group(n):
    if n == base or n.startswith("abl_seed"): return "noise (baseline seeds)"
    return n.split("_")[1]
out = []
for n, (c, m) in rows.items():
    out.append([n, group(n), *[m.get(k) for k in fields[2:]]])
with open("results/ablations.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(fields); w.writerows(out)
get = lambda n, k: rows[n][1][k] if n in rows else np.nan
C = {"img": "#2a6fbb", "pix": "#c05a2b", "pro": "#3a8f5c"}

# noise floor
seeds = [n for n in rows if n == base or n.startswith("abl_seed")]
if len(seeds) > 1:
    for k in ("image_auroc", "pixel_auroc", "pro"):
        v = [get(n, k) for n in seeds]; print(f"noise floor {k}: mean {np.mean(v):.4f} sd {np.std(v, ddof=1):.4f} (n={len(v)}, range {min(v):.3f}-{max(v):.3f})")

fig, ax = plt.subplots(2, 3, figsize=(15, 8)); ax = ax.ravel()
# 1 layers
L = [("2", "abl_layers_2"), ("3", "abl_layers_3"), ("2+3", base), ("3+4", "abl_layers_34")]
x = np.arange(len(L)); 
for j, (k, col, lab) in enumerate([("image_auroc", C["img"], "image"), ("pixel_auroc", C["pix"], "pixel"), ("pro", C["pro"], "PRO")]):
    ax[0].bar(x + (j - 1) * 0.27, [get(n, k) for _, n in L], 0.27, color=col, label=lab)
ax[0].set_xticks(x, [a for a, _ in L]); ax[0].set_ylim(0.5, 1); ax[0].set_title("Backbone layers"); ax[0].legend()
# 2 backbone
B = [("WRN50", base), ("ResNet18", "abl_backbone_resnet18"), ("DINO ViT-S @448", "abl_dino_448")]
for j, (k, col, lab) in enumerate([("image_auroc", C["img"], "image"), ("pixel_auroc", C["pix"], "pixel"), ("pro", C["pro"], "PRO")]):
    ax[1].bar(np.arange(3) + (j - 1) * 0.27, [get(n, k) for _, n in B], 0.27, color=col, label=lab)
ax[1].set_xticks([0, 1, 2], [a for a, _ in B]); ax[1].set_ylim(0.5, 1); ax[1].set_title("Backbone")
# 3 coreset
K = [("1%", "abl_coreset_0.01"), ("10%", base), ("100%", "abl_coreset_1.0")]
a2 = ax[2]; a2.plot([a for a, _ in K], [get(n, "image_auroc") for _, n in K], "o-", color=C["img"], label="image AUROC")
a2.plot([a for a, _ in K], [get(n, "pro") for _, n in K], "s-", color=C["pro"], label="PRO"); a2.set_ylim(0.8, 1); a2.set_title("Coreset ratio"); a2.legend(loc="lower right")
for i, (a, n) in enumerate(K): a2.annotate(f"{get(n,'bank_mb'):.0f} MB\n{get(n,'ms_per_image_inference'):.0f} ms/img", (i, get(n, "image_auroc")), textcoords="offset points", xytext=(0, -34), ha="center", fontsize=8)
# 4 few-shot
ns = [1, 5, 10, 25, 50, 100]; mu, sd, pts = [], [], []
for n in ns:
    v = [get(r, "image_auroc") for r in rows if re.fullmatch(rf"abl_fewshot_n{n}_s\d", r)]
    mu.append(np.mean(v) if v else np.nan); sd.append(np.std(v, ddof=1) if len(v) > 1 else 0); pts.append(v)
ax[3].errorbar(ns, mu, sd, fmt="o-", color=C["img"], capsize=3, label="image AUROC (mean ± sd over subsets)")
for n, v in zip(ns, pts): ax[3].scatter([n] * len(v), v, s=10, color=C["img"], alpha=.4)
ax[3].axhline(get(base, "image_auroc"), ls="--", color="gray", label="300 images, 10% coreset"); ax[3].set_xscale("log"); ax[3].set_xticks(ns, ns)
ax[3].set_title("Few-shot (full bank)"); ax[3].set_xlabel("training images"); ax[3].legend(fontsize=8)
# 5 resolution
Rz = [("128", "abl_res_128"), ("224 crop", "abl_res_256_crop224"), ("256", base), ("384", "abl_res_384")]
for j, (k, col, lab) in enumerate([("image_auroc", C["img"], "image"), ("pixel_auroc", C["pix"], "pixel"), ("pro", C["pro"], "PRO")]):
    ax[4].bar(np.arange(4) + (j - 1) * 0.27, [get(n, k) for _, n in Rz], 0.27, color=col, label=lab)
ax[4].set_xticks(range(4), [a for a, _ in Rz]); ax[4].set_ylim(0.5, 1); ax[4].set_title("Resolution / crop")
# 6 combinations of the best single changes
Cm = [("base\nL2+3 256", base), ("L2\n256", "abl_layers_2"), ("L2+3\n384", "abl_res_384"), ("L2\n384", "abl_L2_384")]
for j, (k, col, lab) in enumerate([("image_auroc", C["img"], "image"), ("pixel_auroc", C["pix"], "pixel"), ("pro", C["pro"], "PRO")]):
    ax[5].bar(np.arange(4) + (j - 1) * 0.27, [get(n, k) for _, n in Cm], 0.27, color=col, label=lab)
ax[5].set_xticks(range(4), [a for a, _ in Cm]); ax[5].set_ylim(0.9, 1); ax[5].set_title("Combining the two best single changes")
plt.tight_layout(); plt.savefig("results/m5_ablations.png", dpi=70); print("wrote results/ablations.csv, results/m5_ablations.png")
