"""M10: object-centred preprocessing (src/crop.py) for background/shift robustness. python src/robust_crop.py -> results/m10_crop.csv
Plan and hypotheses: EXPERIMENTS.md M10. Same preprocessing for train, validation and test; thresholds from 20 clean held-out good images."""
import sys, csv, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data, eval as E, perturb as P, crop
from src.patchcore import PatchCore, save_model, load_model

ROOT, SIZE = "data/mvtec_screw/screw", 256
cache = Path(ROOT).parent / "cache"
tr, _, _, _, _ = data.load_arrays(ROOT, "train", SIZE, cache); te, lab, types, mask, _ = data.load_arrays(ROOT, "test", SIZE, cache)
fit_i, val_i = data.split_train_val(len(tr), 20, 0)

def conditions():
    yield "clean", "clean", 0, te, mask
    for d in (4, 8, 16): x, m = P.shift(te, mask, d); yield f"shift {d}px", "shift", d, x, m
    for k in ("dark", "bright", "texture", "gradient"): yield f"background {k}", "background", k, P.swap_background(te, k), mask
    yield "blur 1", "regression", 1, P.blur(te, 1), mask
    yield "noise 10", "regression", 10, P.noise(te, 10), mask
    x, m = P.rotate(te, mask, 15); yield "rotate 15deg", "regression", 15, x, m
    yield "brightness x1.2", "regression", 1.2, P.gain(te, 1.2), mask

rows = []
for mode in ("none", "mask", "center", "both"):
    path = f"results/models/m10_{mode}.pt"
    if Path(path).exists(): pc = load_model(path)
    else:
        t = time.time(); pc = PatchCore("wide_resnet50_2", (2,), 1024, 0.1, 3, 4, "torch", 0).fit(crop.prep(tr[fit_i], mode)[0]); save_model(pc, path); print(f"[{mode}] fit {time.time()-t:.0f}s", flush=True)
    vmaps, vs = pc.score(crop.prep(tr[val_i], mode)[0]); thr = float(vs.max())
    for cname, fam, lvl, x, m in conditions():
        xp, sh = crop.prep(x, mode); mp = crop.shift_masks(m, sh) if mode in ("center", "both") else m
        maps, sc = pc.score(xp); r = E.evaluate(lab, sc, mp, maps)
        rows.append(dict(mode=mode, condition=cname, family=fam, level=lvl, image_auroc=r["image_auroc"], pixel_auroc=r["pixel_auroc"], pro=r["pro"], thr=thr,
                         fpr=float((sc[lab == 0] > thr).mean()), recall=float((sc[lab == 1] > thr).mean())))
        print(f"[{mode}] {cname:18s} img {r['image_auroc']:.3f} pix {r['pixel_auroc']:.3f} PRO {r['pro']:.3f} | FPR {rows[-1]['fpr']:.2f} recall {rows[-1]['recall']:.2f}", flush=True)
    with open("results/m10_crop.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("done")
