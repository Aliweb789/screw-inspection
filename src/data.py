"""MVTec-style dataset loading. Layout: <root>/{train/good, test/<type>, ground_truth/<type>}."""
from pathlib import Path
import numpy as np
from PIL import Image

def list_split(root, split):
    """Return [(image_path, defect_type, mask_path|None)] for split in {'train','test'}."""
    root = Path(root); items = []
    for d in sorted((root / split).iterdir()):
        if not d.is_dir(): continue
        for p in sorted(d.glob("*.png")) + sorted(d.glob("*.jpg")):
            m = root / "ground_truth" / d.name / f"{p.stem}_mask.png"
            items.append((p, d.name, m if m.exists() else None))
    return items

def load_image(p): return np.array(Image.open(p).convert("RGB"))
def load_mask(p, shape):
    return (np.array(Image.open(p).convert("L")) > 0) if p else np.zeros(shape[:2], bool)


def load_arrays(root, split, size=256, cache_dir=None):
    """Load a split as arrays. images uint8 (N,S,S,3), labels (N,) 0/1, types list, masks bool (N,S,S).
    Images are resized with area/bilinear interpolation, masks with nearest neighbour then re-binarised."""
    import cv2
    cache = Path(cache_dir) / f"{split}_{size}.npz" if cache_dir else None
    if cache and cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["images"], z["labels"], list(z["types"]), z["masks"], list(z["paths"])
    items = list_split(root, split)
    imgs, masks = [], []
    for p, t, m in items:
        im = load_image(p)
        imgs.append(cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA))
        mk = load_mask(m, im.shape).astype(np.uint8)
        masks.append(cv2.resize(mk, (size, size), interpolation=cv2.INTER_NEAREST).astype(bool))
    out = (np.stack(imgs), np.array([t != "good" for _, t, _ in items], int),
           [t for _, t, _ in items], np.stack(masks), [str(p) for p, _, _ in items])
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, images=out[0], labels=out[1], types=np.array(out[2]), masks=out[3], paths=np.array(out[4]))
    return out


def split_train_val(n, n_val=20, seed=0):
    """Seeded split of train/good indices. Validation images are NEVER used for fitting, only for the threshold."""
    idx = np.random.default_rng(seed).permutation(n)
    return np.sort(idx[n_val:]), np.sort(idx[:n_val])


def normalize_brightness(images, target=200.0):
    """Per-image gain so the image's median grey level equals `target`. Uses only the image itself (no labels)."""
    x = images.astype(np.float32)
    med = np.median(x.reshape(len(x), -1), axis=1).reshape(-1, 1, 1, 1)
    return np.clip(x * target / med, 0, 255).astype(np.uint8)


def load_custom(root, split, size=256, crop=None):
    """Load our own photos (<root>/train/good, <root>/test/<type>) with the SAME fixed crop used by sanity_check.py.
    Returns images uint8 (N,S,S,3 RGB), labels (N,), types, masks (None: we have no pixel masks), paths.
    crop = (x, y, w, h) in original pixels; default: <root>/crop.json if present."""
    import cv2, json
    root = Path(root)
    if crop is None and (root / "crop.json").exists():
        crop = tuple(json.load(open(root / "crop.json"))["crop"])
    imgs, types, paths = [], [], []
    for d in sorted((root / split).iterdir()):
        if not d.is_dir(): continue
        for p in sorted(d.glob("*.jpg")) + sorted(d.glob("*.jpeg")) + sorted(d.glob("*.png")):
            im = cv2.imread(str(p))                    # applies EXIF orientation, like sanity_check
            if crop is not None:
                x, y, w, h = crop
                assert x >= 0 and y >= 0 and x + w <= im.shape[1] and y + h <= im.shape[0], f"crop outside image: {p}"
                im = im[y:y + h, x:x + w]
            imgs.append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_AREA))
            types.append(d.name); paths.append(str(p))
    labels = np.array([t != "good" for t in types], int)
    return (np.stack(imgs) if imgs else np.zeros((0, size, size, 3), np.uint8)), labels, types, None, paths
