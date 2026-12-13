"""M6 follow-up controls: separate real sensitivity from artifacts of the test itself.
 1) lossless rotations (np.rot90: no interpolation) vs interpolating rotations; half-pixel resample control (pure interpolation blur).
 2) is the score driven by background brightness under brightness/lamp perturbations? (Spearman within each class)"""
import sys, json
from pathlib import Path
import numpy as np, cv2
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data, eval as E, perturb as P
from src.patchcore import load_model
ROOT = "data/mvtec_screw/screw"
te, lab, types, mask, _ = data.load_arrays(ROOT, "test", 256, Path(ROOT).parent / "cache")
pc = load_model("results/models/screw_L2_256.pt"); thr = json.load(open("results/m6_config.json"))["threshold_val_max"]
bgb = lambda x: np.median(x.mean(-1).reshape(len(x), -1), 1)

def go(name, x, m):
    maps, sc = pc.score(x, 16); r = E.evaluate(lab, sc, m, maps)
    print(f"{name:34s} img {r['image_auroc']:.3f} pix {r['pixel_auroc']:.3f} PRO {r['pro']:.3f} | FPR {float((sc[lab==0]>thr).mean()):.2f} recall {float((sc[lab==1]>thr).mean()):.2f}", flush=True)
    return sc

print("== 1) rotation controls")
for k in (1, 2, 3): go(f"LOSSLESS rot{90*k} (np.rot90)", np.ascontiguousarray(np.rot90(te, k, (1, 2))), np.ascontiguousarray(np.rot90(mask, k, (1, 2))))
M = np.float32([[1, 0, 0.5], [0, 1, 0.5]])
xh = np.stack([cv2.warpAffine(i, M, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for i in te])
go("RESAMPLE control (half-px shift)", xh, mask)
x, m = P.rotate(te, mask, 90); go("interpolating rot 90 (earlier test)", x, m)

print("\n== 2) does the score follow background brightness?  (Spearman of image score vs median background level)")
b0 = bgb(te); print(f"clean: bg brightness gives image AUROC {E.image_auroc(lab, b0):.3f} on its own (M2 confound); good mean {b0[lab==0].mean():.0f}, defective mean {b0[lab==1].mean():.0f}")
for name, x in [("clean", te), ("brightness x1.2", P.gain(te, 1.2)), ("lamp gradient 0.3", P.lamp_gradient(te, 0.3)), ("lamp gradient 0.4", P.lamp_gradient(te, 0.4))]:
    sc = pc.score(x, 16)[1]; b = bgb(x)
    print(f"{name:20s} image AUROC {E.image_auroc(lab, sc):.3f} | bg-brightness AUROC {E.image_auroc(lab, b):.3f} | Spearman(score, bg): good {spearmanr(sc[lab==0], b[lab==0])[0]:+.2f}  defective {spearmanr(sc[lab==1], b[lab==1])[0]:+.2f} | mean score good {sc[lab==0].mean():.2f} defective {sc[lab==1].mean():.2f}")
