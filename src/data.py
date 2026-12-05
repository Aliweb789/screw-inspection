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
