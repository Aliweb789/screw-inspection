"""M11 step 1: 10-fold out-of-fold good-image scores with the fast config. python src/threshold_cv.py -> results/m11_oof.npz (resumes)"""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data
from src.patchcore import PatchCore

ROOT, K = "data/mvtec_screw/screw", 10
tr, _, _, _, _ = data.load_arrays(ROOT, "train", 256, Path(ROOT).parent / "cache")
folds = np.array_split(np.random.default_rng(0).permutation(len(tr)), K)
out = Path("results/m11_oof.npz"); scores = np.full(len(tr), np.nan)
if out.exists(): scores = np.load(out)["scores"]
for k, idx in enumerate(folds):
    if not np.isnan(scores[idx]).any(): print(f"fold {k} done earlier"); continue
    rest = np.setdiff1d(np.arange(len(tr)), idx); t = time.time()
    pc = PatchCore("wide_resnet50_2", (2,), 1024, 0.1, 3, 4, "torch", 0, log=lambda *a: None).fit(tr[rest])
    scores[idx] = pc.score(tr[idx])[1]; np.savez(out, scores=scores, folds=np.concatenate([[i] * len(f) for i, f in enumerate(folds)]), order=np.concatenate(folds))
    print(f"fold {k}: fit on {len(rest)}, scored {len(idx)} images in {time.time()-t:.0f}s; fold median {np.median(scores[idx]):.3f} max {scores[idx].max():.3f}", flush=True)
print("done; OOF median %.3f, 95th %.3f, 99th %.3f, max %.3f" % (np.median(scores), *np.percentile(scores, [95, 99]), scores.max()))
