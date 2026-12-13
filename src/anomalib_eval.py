"""Evaluate anomalib predictions with MY eval.py (main venv). python src/anomalib_eval.py padim patchcore"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data, eval as E
ROOT = "data/mvtec_screw/screw"
te, lab, types, mask, paths = data.load_arrays(ROOT, "test", 256, Path(ROOT).parent / "cache")
key = lambda p: "/".join(Path(p).parts[-2:])
order = {key(p): i for i, p in enumerate(paths)}
for name in sys.argv[1:]:
    z = np.load(f"results/anomalib/{name}/preds.npz"); idx = np.array([order[key(p)] for p in z["paths"]])
    assert len(set(idx)) == len(te), "path alignment failed"
    inv = np.argsort(idx); sc = z["scores"][inv]; maps = z["maps"].astype(np.float32)[inv]
    print(f"{name}: unique image scores {len(np.unique(sc))}/{len(sc)}, max-score ties {int((sc == sc.max()).sum())}, map shape {maps.shape}, score range {sc.min():.3f}..{sc.max():.3f}, map range {maps.min():.3f}..{maps.max():.3f}")
    m = E.evaluate(lab, sc, mask, maps); t = json.load(open(f"results/anomalib/{name}/timing.json"))
    m.update(timing=t); json.dump(m, open(f"results/anomalib/{name}/metrics.json", "w"), indent=1, default=float)
    print(f"  image AUROC {m['image_auroc']:.4f}  pixel AUROC {m['pixel_auroc']:.4f}  PRO {m['pro']:.4f} | fit {t['seconds_fit']:.0f}s, predict {t['ms_per_image_predict']:.0f} ms/img on {t['accelerator']}")
    for k, v in m.items():
        if isinstance(v, dict) and "image_auroc" in v: print(f"    {k:18s} img {v['image_auroc']:.3f} pix {v['pixel_auroc']:.3f} PRO {v['pro']:.3f}")
