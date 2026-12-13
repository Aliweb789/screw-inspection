"""M8 logical-anomaly case built from MVTec screw test-GOOD images (no download).
TWO SCREWS: paste a second normal screw (feathered, random rotation/position, no overlap) -> every patch normal, count wrong.
SEAM ONLY (control): same shape/position/feathering, but the pasted content is donor BACKGROUND (object inpainted away) -> paste-edge artifacts without an extra screw.
python src/logical.py -> results/m8_logical.png, results/m8_logical.json"""
import sys, json
from pathlib import Path
import numpy as np, cv2, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data, eval as E
from src.infer import Detector

ROOT = "data/mvtec_screw/screw"; rng = np.random.default_rng(0)
te, lab, types, mask, _ = data.load_arrays(ROOT, "test", 256, Path(ROOT).parent / "cache")
good = te[lab == 0]; det = Detector("mps")

def seg(im):
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32); m = (np.abs(g - np.median(g)) > 25).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))   # TIGHT mask: no dilation, so no donor-background halo
    n, cc, st, _ = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); return (cc == k).astype(np.uint8)

def make(base, donor):
    gain = np.median(base) / np.median(donor); donor = np.clip(donor.astype(np.float32) * gain, 0, 255).astype(np.uint8)   # match donor background level to the base
    mb, md = seg(base), seg(donor); ys, xs = np.where(md); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop_rgb = donor[y0:y1, x0:x1]; crop_a = md[y0:y1, x0:x1].astype(np.float32)
    bg = cv2.inpaint(donor, cv2.dilate(md, np.ones((9, 9), np.uint8)), 5, cv2.INPAINT_TELEA)[y0:y1, x0:x1]
    avoid = cv2.dilate(mb, np.ones((9, 9), np.uint8))
    for _ in range(4000):
        ang = rng.uniform(0, 360); h, w = crop_a.shape; L = int(np.hypot(h, w)) + 2
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0); M[0, 2] += L / 2 - w / 2; M[1, 2] += L / 2 - h / 2
        ra = cv2.warpAffine(crop_a, M, (L, L)); rr = cv2.warpAffine(crop_rgb, M, (L, L), borderMode=cv2.BORDER_REPLICATE); rb = cv2.warpAffine(bg, M, (L, L), borderMode=cv2.BORDER_REPLICATE)
        yy, xx = np.where(ra > 0.5); by0, by1, bx0, bx1 = yy.min(), yy.max() + 1, xx.min(), xx.max() + 1
        ra, rr, rb = ra[by0:by1, bx0:bx1], rr[by0:by1, bx0:bx1], rb[by0:by1, bx0:bx1]; hh, ww = ra.shape
        if hh >= 256 - 8 or ww >= 256 - 8: continue
        py, px = rng.integers(4, 256 - hh - 3), rng.integers(4, 256 - ww - 3)
        full = np.zeros((256, 256), np.float32); full[py:py + hh, px:px + ww] = ra
        if (np.logical_and(full > 0.05, avoid > 0)).any(): continue
        a = cv2.GaussianBlur(ra, (0, 0), 0.8)[..., None]; outs = []
        for content in (rr, rb):
            o = base.copy().astype(np.float32); o[py:py + hh, px:px + ww] = a * content + (1 - a) * o[py:py + hh, px:px + ww]; outs.append(o.clip(0, 255).astype(np.uint8))
        reg = np.zeros((256, 256), bool); reg[max(0, py - 6):py + hh + 6, max(0, px - 6):px + ww + 6] = True
        return outs[0], outs[1], reg
    return None

two, seam, reg = [], [], []; src = []
for i, b in enumerate(good):
    r = make(b, good[(i + 1 + rng.integers(0, len(good) - 1)) % len(good)])
    if r: two.append(r[0]); seam.append(r[1]); reg.append(r[2]); src.append(i)
two, seam, reg = np.stack(two), np.stack(seam), np.stack(reg); print(f"built {len(two)}/{len(good)} pairs (placement failures: {len(good) - len(two)})")
def score(x): return [det(i)[1:3] for i in x]
sg = np.array([det(i)[2] for i in good]); R2 = score(two); RS = score(seam)
s2 = np.array([s for _, s in R2]); ss = np.array([s for _, s in RS]); thr = det.threshold
hot = lambda R: np.mean([reg[k][np.unravel_index(np.argmax(m), m.shape)] for k, (m, _) in enumerate(R)])
a = lambda neg, pos: E.image_auroc(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos])
out = dict(n=len(two), median_good=float(np.median(sg)), median_two=float(np.median(s2)), median_seam=float(np.median(ss)),
           auroc_two_vs_good=a(sg, s2), auroc_seam_vs_good=a(sg, ss), auroc_two_vs_seam=a(ss, s2),
           flag_rate_two=float((s2 > thr).mean()), flag_rate_seam=float((ss > thr).mean()), flag_rate_good=float((sg > thr).mean()),
           peak_on_pasted_region_two=float(hot(R2)), peak_on_pasted_region_seam=float(hot(RS)), threshold=thr)
print(json.dumps(out, indent=1)); json.dump(out, open("results/m8_logical.json", "w"), indent=1)
ks = list(range(0, len(two), max(1, len(two) // 4)))[:4]; fig, ax = plt.subplots(4, 4, figsize=(11, 11))
for c, k in enumerate(ks):
    ax[0, c].imshow(good[src[k]]); ax[0, c].set_title(f"good, score {sg[src[k]]:.2f}", fontsize=8)
    ax[1, c].imshow(two[k]); ax[1, c].set_title(f"TWO SCREWS, score {s2[k]:.2f}", fontsize=8)
    ax[2, c].imshow(seam[k]); ax[2, c].set_title(f"SEAM ONLY, score {ss[k]:.2f}", fontsize=8)
    ax[3, c].imshow(R2[k][0], cmap="jet", vmin=0, vmax=2 * thr); ax[3, c].set_title("map of two-screws (+ = peak)", fontsize=8)
    y, x = np.unravel_index(np.argmax(R2[k][0]), R2[k][0].shape); ax[3, c].plot(x, y, "w+", ms=12)
for q in ax.ravel(): q.axis("off")
plt.tight_layout(); plt.savefig("results/m8_logical.png", dpi=60)
