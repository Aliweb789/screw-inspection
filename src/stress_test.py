"""M6 stress test. Fit once (or load) the FAST config on clean train images, then perturb the TEST images only.
python src/stress_test.py   -> results/stress_test.csv, results/m6_stress.png, results/models/screw_L2_256.pt"""
import sys, json, time, csv
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data, eval as E, perturb as P
from src.patchcore import PatchCore, save_model, load_model

ROOT, SIZE, MODEL = "data/mvtec_screw/screw", 256, "results/models/screw_L2_256.pt"
cache = Path(ROOT).parent / "cache"
tr, _, _, _, _ = data.load_arrays(ROOT, "train", SIZE, cache)
te, lab, types, mask, _ = data.load_arrays(ROOT, "test", SIZE, cache)
fit_i, val_i = data.split_train_val(len(tr), 20, 0)          # same split as every earlier run (seed 0)
val = tr[val_i]
if Path(MODEL).exists(): pc = load_model(MODEL)
else:
    t = time.time(); pc = PatchCore("wide_resnet50_2", (2,), 1024, 0.1, 3, 4, "torch", 0).fit(tr[fit_i]); save_model(pc, MODEL); print(f"fit {time.time()-t:.0f}s")
_, val_scores = pc.score(val); thr = float(val_scores.max())           # threshold from clean held-out GOOD images only
json.dump(dict(config="WRN50 layer2 256px coreset0.1 seed0", threshold_val_max=thr), open("results/m6_config.json", "w"))

def run(name, family, level, imgs, msk):
    t = time.time(); maps, sc = pc.score(imgs); m = E.evaluate(lab, sc, msk, maps)
    row = dict(condition=name, family=family, level=level, image_auroc=m["image_auroc"], pixel_auroc=m["pixel_auroc"], pro=m["pro"],
               fpr_at_thr=float((sc[lab == 0] > thr).mean()), recall_at_thr=float((sc[lab == 1] > thr).mean()),
               good_median=float(np.median(sc[lab == 0])), defect_median=float(np.median(sc[lab == 1])), seconds=round(time.time() - t, 1))
    print(f"{name:24s} img {row['image_auroc']:.3f} pix {row['pixel_auroc']:.3f} PRO {row['pro']:.3f} | thr {thr:.3f}: FPR {row['fpr_at_thr']:.2f} recall {row['recall_at_thr']:.2f}", flush=True)
    return row, maps, sc

rows = []; r, maps0, sc0 = run("clean", "clean", 0, te, mask); rows.append(r)
np.savez("results/m6_clean_test.npz", maps=maps0.astype("float16"), scores=sc0, labels=lab, types=np.array(types), val_scores=val_scores)
for g in (0.6, 0.8, 1.2, 1.4): rows.append(run(f"brightness x{g}", "brightness gain", g, P.gain(te, g), mask)[0])
for a in (0.1, 0.2, 0.3, 0.4): rows.append(run(f"lamp gradient {a}", "lamp gradient", a, P.lamp_gradient(te, a), mask)[0])
for s in (0.5, 1, 2, 3): rows.append(run(f"blur sigma {s}", "blur", s, P.blur(te, s), mask)[0])
for s in (5, 10, 20, 40): rows.append(run(f"noise sd {s}", "noise", s, P.noise(te, s), mask)[0])
for d in (2, 4, 8, 16): x, m = P.shift(te, mask, d); rows.append(run(f"camera shift {d}px", "camera shift (px)", d, x, m)[0])
for d in (5, 15, 45, 90): x, m = P.rotate(te, mask, d); rows.append(run(f"rotate {d}deg", "rotation (deg)", d, x, m)[0])
for k in ("dark", "bright", "texture", "gradient"): rows.append(run(f"background {k}", "background swap", k, P.swap_background(te, k), mask)[0])
with open("results/stress_test.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("done")
