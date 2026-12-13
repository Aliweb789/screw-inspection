"""Export the fast config to ONNX with a DYNAMIC batch dimension and verify with onnxruntime (parity vs PyTorch path, accuracy, throughput
per batch size). python src/export_onnx.py
Output results/models/screw_L2_256.onnx (+ .onnx.data, keep together): input 'image' float32 (B,3,256,256) RGB in [0,1], any B>=1;
outputs 'anomaly_map' (B,1,256,256), 'score' (B,)."""
import sys, time, json
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import onnx, onnxruntime as ort
from src import data, eval as E
from src.deploy_model import Full
from src.infer import Detector

OUT = "results/models/screw_L2_256.onnx"
mod = Full(use_topk=False, dynamic_batch=True).eval(); ex = torch.rand(2, 3, 256, 256)
with torch.no_grad(): mod(ex)
t = time.time(); torch.onnx.export(mod, (ex,), OUT, input_names=["image"], output_names=["anomaly_map", "score"], opset_version=18, dynamo=True,
                                   dynamic_shapes={"img": {0: torch.export.Dim("batch", min=1, max=64)}})
print(f"exported in {time.time()-t:.0f}s; files: {[(p.name, round(p.stat().st_size/1e6, 1)) for p in Path(OUT).parent.glob('screw_L2_256.onnx*')]}")
onnx.checker.check_model(OUT); m_ = onnx.load(OUT); print("onnx.checker OK; opset", m_.opset_import[0].version, "| input shape", [d.dim_param or d.dim_value for d in m_.graph.input[0].type.tensor_type.shape.dim])

ROOT = "data/mvtec_screw/screw"
te, lab, types, mask, _ = data.load_arrays(ROOT, "test", 256, Path(ROOT).parent / "cache")
det = Detector("mps"); thr = det.threshold; ref = np.array([det(te[i])[2] for i in range(len(te))])
X = (te.astype(np.float32) / 255.0).transpose(0, 3, 1, 2); res = {}
for prov in ("CPUExecutionProvider", "CoreMLExecutionProvider"):
    try: s = ort.InferenceSession(OUT, providers=[prov] if prov == "CPUExecutionProvider" else [prov, "CPUExecutionProvider"])
    except Exception as e: print(prov, "FAILED to load:", str(e)[:200]); continue
    for B in ((1, 2, 7, 16, 32) if prov == "CPUExecutionProvider" else (1, 2, 7)):   # CoreML provider at B>=16 took ~850 ms/img in a first run (and B=32 never finished): excluded, see EXPERIMENTS.md M7e
        try:
            s.run(None, {"image": X[:B]}); ts, sc, maps = [], [], []
            for i in range(0, len(te), B):
                xb = X[i:i + B]; t0 = time.perf_counter(); m, o = s.run(None, {"image": xb}); ts.append((time.perf_counter() - t0, len(xb))); sc += o.tolist(); maps.append(m[:, 0])
        except Exception as e: print(f"{prov} B={B} FAILED: {str(e)[:160]}"); continue
        sc = np.array(sc); maps = np.concatenate(maps); n_img = sum(n for _, n in ts)
        r = dict(batch=B, ms_per_image=1000 * sum(t for t, _ in ts) / n_img, images_per_s=n_img / sum(t for t, _ in ts), max_abs_score_diff=float(np.abs(sc - ref).max()),
                 image_auroc=E.image_auroc(lab, sc), flips=int(((sc > thr) != (ref > thr)).sum()))
        if B == 7: r.update({k: v for k, v in E.evaluate(lab, sc, mask, maps).items() if k in ("pixel_auroc", "pro")})
        res.setdefault(prov, []).append(r)
        print(f"{prov[:4]} B={B:2d}: {r['ms_per_image']:6.1f} ms/img ({r['images_per_s']:5.1f} img/s) | max score diff {r['max_abs_score_diff']:.5f} | image AUROC {r['image_auroc']:.4f} | flips {r['flips']}" + (f" | pixel {r['pixel_auroc']:.4f} PRO {r['pro']:.4f}" if "pro" in r else ""), flush=True)
print(f"reference PyTorch/MPS image AUROC {E.image_auroc(lab, ref):.4f}")
json.dump(res, open("results/m7_onnx_check.json", "w"), indent=1)
