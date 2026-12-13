"""Image perturbations for the robustness study. All take/return uint8 RGB arrays (N,H,W,3).
Geometric ones also transform the ground-truth masks (N,H,W) so pixel metrics stay valid."""
import numpy as np, cv2


def gain(x, g):
    return np.clip(x.astype(np.float32) * g, 0, 255).astype(np.uint8)


def lamp_gradient(x, a):
    """Lamp moved sideways: illumination ramps linearly across the frame, left (1-a) -> right (1+a)."""
    ramp = (1 + a * np.linspace(-1, 1, x.shape[2], dtype=np.float32)).reshape(1, 1, -1, 1)
    return np.clip(x.astype(np.float32) * ramp, 0, 255).astype(np.uint8)


def blur(x, sigma):
    return np.stack([cv2.GaussianBlur(i, (0, 0), sigma) for i in x])


def noise(x, sd, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(x.astype(np.float32) + rng.normal(0, sd, x.shape), 0, 255).astype(np.uint8)


def _warp(x, m, M):
    h, w = x.shape[1:3]
    xi = np.stack([cv2.warpAffine(i, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for i in x])
    mi = np.stack([cv2.warpAffine(i.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) for i in m]).astype(bool)
    return xi, mi


def shift(x, m, d):
    """Camera nudged by d px diagonally (d at 256-px scale)."""
    return _warp(x, m, np.float32([[1, 0, d], [0, 1, d]]))


def rotate(x, m, deg):
    h, w = x.shape[1:3]
    return _warp(x, m, cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0))


def swap_background(x, kind, seed=0):
    """Segment the object (differs from the median background by >25 grey levels, closed + dilated, feathered edge)
    and paste it on a different background: dark / bright / textured / gradient."""
    rng = np.random.default_rng(seed); out = []
    for im in x:
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32); bg = np.median(g)
        m = (np.abs(g - bg) > 25).astype(np.uint8)
        m = cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), np.ones((5, 5), np.uint8))
        a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)[..., None]
        H, W = g.shape
        if kind == "dark": nb = np.full((H, W, 3), 90, np.float32)
        elif kind == "bright": nb = np.full((H, W, 3), 235, np.float32)
        elif kind == "texture":
            t = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 6); t = 150 + 45 * t / t.std()
            nb = np.repeat(t[..., None], 3, 2)
        elif kind == "gradient": nb = np.repeat((np.linspace(120, 230, W, dtype=np.float32)[None, :, None] * np.ones((H, 1, 1))), 3, 2)
        else: raise ValueError(kind)
        out.append((a * im + (1 - a) * nb).clip(0, 255).astype(np.uint8))
    return np.stack(out)
