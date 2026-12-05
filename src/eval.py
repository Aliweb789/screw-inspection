"""Metrics: image AUROC, pixel AUROC, PRO.  Inputs are numpy arrays; higher score = more anomalous."""
import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score


def image_auroc(labels, scores):
    return float(roc_auc_score(labels, scores))


def pixel_auroc(masks, maps):
    """AUROC over every pixel of every test image pooled together (good images contribute all-negative pixels)."""
    return float(roc_auc_score(masks.reshape(-1).astype(int), maps.reshape(-1)))


def pro_score(masks, maps, fpr_max=0.3, n_bins=1000):
    """Per-Region Overlap (Bergmann et al.). Each connected defect region counts equally, so a tiny defect weighs
    as much as a huge one (pixel AUROC is dominated by big regions and by easy background).
    Sweep a threshold t: FPR(t) = fraction of normal pixels above t; PRO(t) = mean over regions of
    (fraction of the region above t).  Area under PRO vs FPR for FPR<=fpr_max, divided by fpr_max.
    Histogram trick: instead of re-thresholding each map n_bins times, histogram scores once per region."""
    edges = np.linspace(maps.min(), maps.max(), n_bins + 1)
    normal_hist = np.histogram(maps[~masks], bins=edges)[0].astype(float)
    region_hists = []
    for m, a in zip(masks, maps):
        if not m.any():
            continue
        lab, n = ndimage.label(m)
        for r in range(1, n + 1):
            region_hists.append(np.histogram(a[lab == r], bins=edges)[0].astype(float))
    # fraction of pixels with score >= each lower edge (thresholds from low to high)
    def above(h): return 1.0 - np.concatenate([[0], np.cumsum(h)])[:-1] / h.sum()
    fpr = above(normal_hist)
    pro = np.mean([above(h) for h in region_hists], axis=0)
    order = np.argsort(fpr)                      # fpr decreases as t increases -> sort ascending
    fpr, pro = fpr[order], pro[order]
    keep = fpr <= fpr_max
    f = np.concatenate([fpr[keep], [fpr_max]])
    p = np.concatenate([pro[keep], [np.interp(fpr_max, fpr, pro)]])
    return float(np.trapezoid(p, f) / fpr_max)


def evaluate(labels, scores, masks=None, maps=None, types=None):
    out = {"image_auroc": image_auroc(labels, scores)}
    if maps is not None:
        out["pixel_auroc"] = pixel_auroc(masks, maps)
        out["pro"] = pro_score(masks, maps)
    if types is not None:   # per defect type: that type's defective images vs ALL good test images
        types = np.array(types); per = {}
        for t in sorted(set(types) - {"good"}):
            sel = (types == t) | (types == "good")
            d = {"image_auroc": image_auroc(labels[sel], scores[sel])}
            if maps is not None:
                d["pixel_auroc"] = pixel_auroc(masks[sel], maps[sel]); d["pro"] = pro_score(masks[sel], maps[sel])
            per[t] = d
        out["per_type"] = per
    return out


if __name__ == "__main__":   # sanity checks on synthetic data
    rng = np.random.default_rng(0)
    N, S = 40, 64
    masks = np.zeros((N, S, S), bool)
    for i in range(N // 2):
        y, x = rng.integers(8, S - 16, 2); masks[i, y:y + 6, x:x + 6] = True
    labels = masks.any((1, 2)).astype(int)
    perfect = masks.astype(float) + 0.01 * rng.random((N, S, S))
    rand = rng.random((N, S, S))
    for name, mp in [("perfect", perfect), ("random", rand)]:
        print(name, evaluate(labels, mp.max((1, 2)), masks, mp))
    # PRO vs pixel AUROC: a big region found, a small one missed
    big = np.zeros((2, S, S), bool); big[0, :32, :32] = True; big[1, 50:52, 50:52] = True
    mp = np.where(big, 0.0, rng.random((2, S, S)) * 0.5); mp[0, :32, :32] = 1.0
    print("big found/small missed: pixel AUROC %.3f  PRO %.3f" % (pixel_auroc(big, mp), pro_score(big, mp)))
