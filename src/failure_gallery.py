"""M6 failure gallery on the clean test set (fast config). Needs results/m6_clean_test.npz from stress_test.py.
python src/failure_gallery.py -> results/m6_failure_gallery.png + printed diagnostics"""
import sys, json
from pathlib import Path
import numpy as np, cv2, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data

ROOT = "data/mvtec_screw/screw"
te, lab, types, mask, paths = data.load_arrays(ROOT, "test", 256, Path(ROOT).parent / "cache"); types = np.array(types)
z = np.load("results/m6_clean_test.npz"); maps, sc = z["maps"].astype(np.float32), z["scores"]
thr = json.load(open("results/m6_config.json"))["threshold_val_max"]
g = te.mean(-1); screw = np.stack([cv2.dilate((np.abs(x - np.median(x)) > 25).astype(np.uint8), np.ones((9, 9), np.uint8)) for x in g]).astype(bool)

fn = [i for i in np.argsort(sc) if lab[i] == 1][:7]            # lowest-scoring defects (all below thr if missed)
fp = [i for i in np.argsort(-sc) if lab[i] == 0][:7]           # highest-scoring good images
print(f"threshold (max of 20 held-out good) = {thr:.3f}")
print(f"missed defects: {int(((sc < thr) & (lab == 1)).sum())}/{int(lab.sum())}   false alarms: {int(((sc > thr) & (lab == 0)).sum())}/{int((lab == 0).sum())}")

def diag(i):
    m, mk = maps[i], mask[i]; y, x = np.unravel_index(np.argmax(m), m.shape)
    gt_dil = cv2.dilate(mk.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool) if mk.any() else mk
    return dict(peak=(int(x), int(y)), peak_on_screw=bool(screw[i][y, x]), peak_in_gt=bool(gt_dil[y, x]) if mk.any() else None,
                gt_max=float(m[mk].max()) if mk.any() else np.nan, out_max=float(m[~gt_dil].max()) if mk.any() else float(m.max()),
                area=100 * mk.mean())
print("\nFALSE NEGATIVES (lowest-scoring defects):")
for i in fn:
    d = diag(i); print(f"  #{i:3d} {types[i]:18s} score {sc[i]:.3f} (thr {thr:.3f}) defect {d['area']:.2f}% of image | peak inside defect: {d['peak_in_gt']} | max in defect {d['gt_max']:.3f} vs max elsewhere {d['out_max']:.3f}")
print("\nFALSE POSITIVES (highest-scoring good images):")
for i in fp:
    d = diag(i); print(f"  #{i:3d} good score {sc[i]:.3f} | hottest spot on the screw: {d['peak_on_screw']} at {d['peak']} | screw mean grey {g[i][screw[i]].mean():.0f}, background {np.median(g[i]):.0f}")
# summary over ALL missed defects
mis = np.where((sc < thr) & (lab == 1))[0]
if len(mis):
    inside = [diag(i)["peak_in_gt"] for i in mis]; print(f"\nOf {len(mis)} missed defects, the map's peak lies on the defect in {sum(inside)} ({100*sum(inside)/len(mis):.0f}%): "
          f"those are 'found but scored below threshold'; the rest are 'distracted by a hotter normal region'.")
    for t in sorted(set(types[mis])): print(f"  missed {t}: {int((types[mis]==t).sum())}/{int((types==t).sum())}")

vmax = np.percentile(maps, 99.9)
fig, ax = plt.subplots(4, 7, figsize=(20, 11.5))
for r, (idx, title) in enumerate([(fn, "MISSED defect"), (fp, "FALSE ALARM")]):
    for j, i in enumerate(idx):
        im = te[i].copy(); cs, _ = cv2.findContours(mask[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(im, cs, -1, (255, 0, 0), 1)
        ax[2 * r, j].imshow(im); ax[2 * r, j].set_title(f"{title}: {types[i]}\nscore {sc[i]:.3f} (thr {thr:.3f})", fontsize=8)
        ax[2 * r + 1, j].imshow(maps[i], cmap="jet", vmin=0, vmax=vmax); y, x = np.unravel_index(np.argmax(maps[i]), maps[i].shape); ax[2 * r + 1, j].plot(x, y, "w+", ms=10)
for a in ax.ravel(): a.axis("off")
plt.suptitle("Failure gallery (clean test, fast config). Red outline = ground-truth defect, white + = hottest point of the map. Same colour scale throughout.")
plt.tight_layout(); plt.savefig("results/m6_failure_gallery.png", dpi=60); print("wrote results/m6_failure_gallery.png")
