"""Parity + latency of the CoreML export vs the PyTorch deployment path, and test-set AUROC from the CoreML scores. Main venv."""
import sys, time, json
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import coremltools as ct
from src import data, eval as E
from src.infer import Detector

ROOT = "data/mvtec_screw/screw"
te, lab, types, mask, _ = data.load_arrays(ROOT, "test", 256, Path(ROOT).parent / "cache")
det = Detector("mps"); thr = det.threshold
ref_scores = np.array([det(te[i])[2] for i in range(len(te))])
res = {}
for prec in ("fp32", "fp16"):
    for cu_name in ("CPU_ONLY", "CPU_AND_GPU", "ALL"):
        m = ct.models.MLModel(f"results/models/screw_L2_256_{prec}.mlpackage", compute_units=getattr(ct.ComputeUnit, cu_name))
        pil = [Image.fromarray(x) for x in te]
        for i in range(3): m.predict({"image": pil[i]})
        ts = []; scores = []; maps = []
        for i in range(len(te)):
            t = time.perf_counter(); o = m.predict({"image": pil[i]}); ts.append(time.perf_counter() - t)
            scores.append(float(np.asarray(o["score"]).ravel()[0])); maps.append(np.asarray(o["anomaly_map"]).reshape(256, 256))
        sc = np.array(scores); maps = np.stack(maps)
        r = dict(max_abs_score_diff=float(np.abs(sc - ref_scores).max()), mean_abs_score_diff=float(np.abs(sc - ref_scores).mean()),
                 image_auroc=E.image_auroc(lab, sc), flips_vs_pytorch_at_thr=int(((sc > thr) != (ref_scores > thr)).sum()),
                 median_ms=1000 * float(np.median(ts)), p95_ms=1000 * float(np.percentile(ts, 95)))
        if cu_name == "ALL": r.update({k: v for k, v in E.evaluate(lab, sc, mask, maps).items() if k in ("pixel_auroc", "pro")})
        res[f"{prec}/{cu_name}"] = r
        print(f"{prec} {cu_name:12s} median {r['median_ms']:.1f} ms (p95 {r['p95_ms']:.1f}) | score diff max {r['max_abs_score_diff']:.4f} mean {r['mean_abs_score_diff']:.5f} | image AUROC {r['image_auroc']:.4f} | decision flips {r['flips_vs_pytorch_at_thr']}" + (f" | pixel {r['pixel_auroc']:.4f} PRO {r['pro']:.4f}" if "pro" in r else ""), flush=True)
print(f"reference PyTorch/MPS: image AUROC {E.image_auroc(lab, ref_scores):.4f}")
json.dump(res, open("results/m7_coreml_check.json", "w"), indent=1)
