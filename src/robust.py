"""M9: blur/noise robustness fixes. python src/robust.py -> results/m9_robust.csv (+ saved models results/models/m9_*.pt)
See EXPERIMENTS.md M9 for the pre-registered plan. Only TRAIN good images are augmented; thresholds from 20 clean held-out good images."""
import sys, csv, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data, eval as E, perturb as P
from src.patchcore import PatchCore, save_model, load_model

ROOT, SIZE = "data/mvtec_screw/screw", 256
cache = Path(ROOT).parent / "cache"
tr, _, _, _, _ = data.load_arrays(ROOT, "train", SIZE, cache); te, lab, types, mask, _ = data.load_arrays(ROOT, "test", SIZE, cache)
fit_i, val_i = data.split_train_val(len(tr), 20, 0); fit_imgs, val = tr[fit_i], tr[val_i]
rng = np.random.default_rng(123)                                 # training-augmentation randomness (test noise uses perturb's seed 0)

def aug_blur(x): return np.stack([P.blur(i[None], s)[0] for i, s in zip(x, rng.uniform(0.3, 2.0, len(x)))])
def aug_noise(x): return np.stack([P.noise(i[None], sd, seed=int(rng.integers(1, 2**31)))[0] for i, sd in zip(x, rng.uniform(3, 15, len(x)))])

def mix(x):
    k = rng.integers(0, 3, len(x)); out = x.copy()
    if (k == 1).any(): out[k == 1] = aug_blur(x[k == 1])
    if (k == 2).any(): out[k == 2] = aug_noise(x[k == 2])
    return out

def get_model(name):
    path = f"results/models/m9_{name}.pt"
    if Path(path).exists(): return load_model(path)
    if name == "base": return load_model("results/models/screw_L2_256.pt")
    imgs = mix(fit_imgs) if name == "augmix" else np.concatenate([fit_imgs, aug_blur(fit_imgs), aug_noise(fit_imgs)])
    ratio = 0.1 if name == "augmix" else 30720 / (len(imgs) * 1024)
    t = time.time(); pc = PatchCore("wide_resnet50_2", (2,), 1024, ratio, 3, 4, "torch", 0).fit(imgs); save_model(pc, path); print(f"[{name}] fit {time.time()-t:.0f}s, bank {len(pc.bank):,}", flush=True)
    return pc

def conditions():
    yield "clean", "clean", 0, te, mask
    for s in (0.5, 1, 2, 3): yield f"blur {s}", "blur", s, P.blur(te, s), mask
    for s in (5, 10, 20, 40): yield f"noise {s}", "noise", s, P.noise(te, s), mask
    yield "brightness x1.2", "regression", 1.2, P.gain(te, 1.2), mask
    yield "lamp 0.3", "regression", 0.3, P.lamp_gradient(te, 0.3), mask
    x, m = P.shift(te, mask, 8); yield "shift 8px", "regression", 8, x, m
    x, m = P.rotate(te, mask, 15); yield "rotate 15deg", "regression", 15, x, m
    yield "background dark", "regression", 0, P.swap_background(te, "dark"), mask

stat = {"raw": lambda m: m.reshape(len(m), -1).max(1), "norm": lambda m: (m - np.median(m.reshape(len(m), -1), 1)[:, None, None]).reshape(len(m), -1).max(1)}
rows = []
for name in ("base", "augmix", "aug3x"):
    pc = get_model(name); vmaps, _ = pc.score(val); thr = {k: float(f(vmaps).max()) for k, f in stat.items()}
    for cname, fam, lvl, x, m in conditions():
        maps, _ = pc.score(x)
        for k, f in stat.items():
            mm = maps - np.median(maps.reshape(len(maps), -1), 1)[:, None, None] if k == "norm" else maps
            sc = f(maps); r = E.evaluate(lab, sc, m, mm)
            rows.append(dict(model=name, score=k, condition=cname, family=fam, level=lvl, image_auroc=r["image_auroc"], pixel_auroc=r["pixel_auroc"], pro=r["pro"],
                             thr=thr[k], fpr=float((sc[lab == 0] > thr[k]).mean()), recall=float((sc[lab == 1] > thr[k]).mean())))
        print(f"[{name}] {cname:16s} " + " | ".join(f"{k}: img {[r for r in rows if r['model']==name and r['score']==k][-1]['image_auroc']:.3f} FPR {[r for r in rows if r['model']==name and r['score']==k][-1]['fpr']:.2f}" for k in stat), flush=True)
    with open("results/m9_robust.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("done")
