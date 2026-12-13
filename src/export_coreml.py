"""M7b: export the FAST config (WRN50 up to layer2, 3x3 pool, 30,720x512 memory bank, NN search, upsample, Gaussian) as ONE CoreML model.
Input: RGB image 256x256. Outputs: anomaly_map (1,1,256,256), score (max of the map).  python src/export_coreml.py
The memory bank is baked in as a constant (63 MB fp32). Parity and latency are checked against src/infer.py."""
import sys, time, json
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import coremltools as ct

from src.deploy_model import Full, S

mod = Full().eval(); ex = torch.rand(1, 3, S, S)
with torch.no_grad(): traced = torch.jit.trace(mod, ex)
res = {}
for prec, name in ((ct.precision.FLOAT32, "fp32"), (ct.precision.FLOAT16, "fp16")):
    t = time.time()
    ml = ct.convert(traced, inputs=[ct.ImageType(name="image", shape=(1, 3, S, S), scale=1 / 255.0, color_layout=ct.colorlayout.RGB)],
                    outputs=[ct.TensorType(name="anomaly_map"), ct.TensorType(name="score")], convert_to="mlprogram", compute_precision=prec,
                    minimum_deployment_target=ct.target.macOS13)
    ml.short_description = "PatchCore (WRN50 layer2, 256px, coreset 10%) trained on MVTec screw good images. Output score is the max of the map; decision threshold 1.191 (see results/m6_config.json)."
    out = f"results/models/screw_L2_256_{name}.mlpackage"; ml.save(out); res[name] = dict(path=out, convert_s=round(time.time() - t, 1)); print("saved", out, flush=True)
json.dump(res, open("results/m7_coreml_export.json", "w"), indent=1)
