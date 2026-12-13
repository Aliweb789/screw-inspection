"""M7b: export the FAST config (WRN50 up to layer2, 3x3 pool, 30,720x512 memory bank, NN search, upsample, Gaussian) as ONE CoreML model.
Input: RGB image 256x256. Outputs: anomaly_map (1,1,256,256), score (max of the map).  python src/export_coreml.py
The memory bank is baked in as a constant (63 MB fp32). Parity and latency are checked against src/infer.py."""
import sys, time, json
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import coremltools as ct
from src.patchcore import load_model
from src.features import MEAN, STD

pc = load_model("results/models/screw_L2_256.pt", log=lambda *a: None); net = pc.fx.net.cpu().eval()
bank = pc.bank.float().cpu(); sigma = pc.sigma; S = 256


class Full(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = net; self.register_buffer("bank", bank.T.contiguous()); self.register_buffer("bank_sq", (bank ** 2).sum(1)[None])
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1)); self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        r = int(4.0 * sigma + 0.5); x = torch.arange(-r, r + 1).float(); k = torch.exp(-0.5 * (x / sigma) ** 2); k /= k.sum()
        self.r = r; self.register_buffer("kv", k.view(1, 1, -1, 1)); self.register_buffer("kh", k.view(1, 1, 1, -1))

    def _sym(self, x, dim):   # scipy 'reflect' = symmetric padding (edge pixel repeated)
        r = self.r; a = x.narrow(dim, 0, r).flip(dim); b = x.narrow(dim, S - r, r).flip(dim); return torch.cat([a, x, b], dim)

    def forward(self, img):                                  # img: (1,3,256,256) in [0,1]
        n = self.net; x = (img - self.mean) / self.std
        x = n.layer2(n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(x))))))
        f = F.avg_pool2d(x, 3, 1, 1)                          # local neighbourhood aggregation
        f = f.permute(0, 2, 3, 1).reshape(1024, 512)           # fixed 32x32 grid x 512-d (constants: avoids shape-dependent ops in conversion)
        d2 = (f ** 2).sum(1, keepdim=True) + self.bank_sq - 2 * f @ self.bank   # |a|^2 + |b|^2 - 2ab
        # topk(1) instead of min(1): CoreML's CPU backend returned 0 for reduce_min/reduce_max over this (1024 x 30720) tensor (found in testing); topk is correct on all backends
        d = (-d2).topk(1, dim=1).values.neg().clamp(min=0).sqrt().reshape(1, 1, 32, 32)
        m = F.interpolate(d, (S, S), mode="bilinear", align_corners=False)
        m = F.conv2d(self._sym(m, 2), self.kv); m = F.conv2d(self._sym(m, 3), self.kh)
        return m, m.reshape(1, -1).topk(1, dim=1).values[:, 0]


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
