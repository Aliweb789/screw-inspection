"""M10 object-centred preprocessing: segment the screw, optionally replace the background by a constant and/or centre the object.
prep(images, mode) -> (images, shifts (N,2) as (dx, dy)); apply the same shift to ground-truth masks with shift_masks()."""
import numpy as np, cv2

FILL = 199  # clean-train median background grey level (measured 198.9 +/- 5.8 over 320 train images; the pre-registration said "~190", the rule was "the clean-train median")


def segment(im, thr=25, ksize=51):
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY); bg = cv2.medianBlur(g, ksize)
    m = (np.abs(g.astype(np.float32) - bg.astype(np.float32)) > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))   # bridge gaps in the outline so the interior can be filled
    n, cc, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2: return np.zeros_like(m), (im.shape[1] / 2, im.shape[0] / 2)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); obj = (cc == k).astype(np.uint8)
    cs, _ = cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); filled = np.zeros_like(obj); cv2.drawContours(filled, cs, -1, 1, -1)   # fill holes: the uniform shaft interior is not 'different from local background'
    ys, xs = np.where(filled); return cv2.dilate(filled, np.ones((5, 5), np.uint8)), (float(xs.mean()), float(ys.mean()))


def prep(images, mode, fill=FILL):
    out, sh = [], []
    for im in images:
        m, (cx, cy) = segment(im); x = im
        if mode in ("mask", "both"):
            x = np.where(m[..., None] > 0, im, np.uint8(fill)).astype(np.uint8)
        dx, dy = (im.shape[1] / 2 - cx, im.shape[0] / 2 - cy) if mode in ("center", "both") else (0.0, 0.0)
        if dx or dy:
            x = cv2.warpAffine(x, np.float32([[1, 0, dx], [0, 1, dy]]), (im.shape[1], im.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(fill,) * 3)
        out.append(x); sh.append((dx, dy))
    return np.stack(out), np.array(sh, np.float32)


def shift_masks(masks, shifts):
    h, w = masks.shape[1:]
    return np.stack([cv2.warpAffine(m.astype(np.uint8), np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), flags=cv2.INTER_NEAREST, borderValue=0).astype(bool) if (dx or dy) else m for m, (dx, dy) in zip(masks, shifts)])
