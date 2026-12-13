"""Export the fast config to ONNX and verify with onnxruntime (parity vs PyTorch path, accuracy, latency). python src/export_onnx.py
Output results/models/screw_L2_256.onnx: input 'image' float32 (1,3,256,256) RGB in [0,1]; outputs 'anomaly_map', 'score'."""
import sys, time, json
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import onnx, onnxruntime as ort
from src import data, eval as E
from src.deploy_model import Full
from src.infer import Detector

OUT = "results/models/screw_L2_256.onnx"
mod = Full(use_topk=False).eval(); ex = torch.rand(1, 3, 256, 256)
with torch.no_grad(): mod(ex)
t = time.time(); torch.onnx.export(mod, (ex,), OUT, input_names=["image"], output_names=["anomaly_map", "score"], opset_version=18, dynamo=True)
print(f"exported in {time.time()-t:.0f}s, {Path(OUT).stat().st_size/1e6:.0f} MB (+ external data: {[p.name for p in Path(OUT).parent.glob('screw_L2_256.onnx*')]})")
onnx.checker.check_model(OUT); print("onnx.checker OK; opset", onnx.load(OUT).opset_import[0].version)

ROOT = "data/mvtec_screw/screw"
te, lab, types, mask, _ = data.load_arrays(ROOT, "test", 256, Path(ROOT).parent / "cache")
det = Detector("mps"); thr = det.threshold; ref = np.array([det(te[i])[2] for i in range(len(te))])
X = (te.astype(np.float32) / 255.0).transpose(0, 3, 1, 2)
res = {}
for prov in ("CPUExecutionProvider", "CoreMLExecutionProvider"):
    try:
        so = ort.SessionOptions(); s = ort.InferenceSession(OUT, so, providers=[prov, "CPUExecutionProvider"] if prov != "CPUExecutionProvider" else [prov])
    except Exception as e: print(prov, "FAILED to load:", str(e)[:200]); continue
    for i in range(3): s.run(None, {"image": X[i:i + 1]})
    ts, sc, maps = [], [], []
    for i in range(len(te)):
        t0 = time.perf_counter(); m, o = s.run(None, {"image": X[i:i + 1]}); ts.append(time.perf_counter() - t0); sc.append(float(o[0])); maps.append(m.reshape(256, 256))
    sc = np.array(sc); r = dict(active=s.get_providers()[0], median_ms=1000 * float(np.median(ts)), p95_ms=1000 * float(np.percentile(ts, 95)),
                                max_abs_score_diff=float(np.abs(sc - ref).max()), image_auroc=E.image_auroc(lab, sc), flips=int(((sc > thr) != (ref > thr)).sum()))
    r.update({k: v for k, v in E.evaluate(lab, sc, mask, np.stack(maps)).items() if k in ("pixel_auroc", "pro")}); res[prov] = r
    print(f"{prov:26s} (active {r['active']}) median {r['median_ms']:.1f} ms (p95 {r['p95_ms']:.1f}) | max score diff {r['max_abs_score_diff']:.5f} | image AUROC {r['image_auroc']:.4f} pixel {r['pixel_auroc']:.4f} PRO {r['pro']:.4f} | flips {r['flips']}", flush=True)
print(f"reference PyTorch/MPS image AUROC {E.image_auroc(lab, ref):.4f}")
json.dump(res, open("results/m7_onnx_check.json", "w"), indent=1)
