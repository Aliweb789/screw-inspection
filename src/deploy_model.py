"""Self-contained PatchCore inference graph for export (CoreML, ONNX): WRN50 up to layer2 -> 3x3 pool -> distance to the baked-in
30,720x512 memory bank -> min -> bilinear upsample -> Gaussian blur (sigma 4, symmetric padding as scipy).
Input (B,3,256,256) RGB in [0,1] (B=1 unless dynamic_batch=True). Outputs (anomaly_map (B,1,256,256), score (B,)). Fixed-batch mode keeps constant shapes on purpose (CoreML conversion)."""
import sys
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.patchcore import load_model
from src.features import MEAN, STD

S = 256


class Full(nn.Module):
    """use_topk=True: topk(1) instead of min/max, needed for CoreML's CPU backend (reduce_min returned 0 there, see EXPERIMENTS.md M7b)."""
    def __init__(self, model="results/models/screw_L2_256.pt", use_topk=True, dynamic_batch=False):
        super().__init__(); self.dynamic = dynamic_batch
        pc = load_model(model, log=lambda *a: None); bank = pc.bank.float().cpu(); sigma = pc.sigma
        self.net = pc.fx.net.cpu().eval(); self.use_topk = use_topk
        self.register_buffer("bank", bank.T.contiguous()); self.register_buffer("bank_sq", (bank ** 2).sum(1)[None])
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1)); self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        r = int(4.0 * sigma + 0.5); x = torch.arange(-r, r + 1).float(); k = torch.exp(-0.5 * (x / sigma) ** 2); k /= k.sum()
        self.r = r; self.register_buffer("kv", k.view(1, 1, -1, 1)); self.register_buffer("kh", k.view(1, 1, 1, -1))

    def _sym(self, x, dim):   # scipy 'reflect' = symmetric padding (edge pixel repeated)
        r = self.r; a = x.narrow(dim, 0, r).flip(dim); b = x.narrow(dim, S - r, r).flip(dim); return torch.cat([a, x, b], dim)

    def forward(self, img):
        n = self.net; x = (img - self.mean) / self.std
        x = n.layer2(n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(x))))))
        f = F.avg_pool2d(x, 3, 1, 1).permute(0, 2, 3, 1)                          # (B, 32, 32, 512)
        if self.dynamic:   # any batch size B; bank searched in 8 chunks so memory is B x 1024 x 3840 floats (16 MB per image), not x 30720
            f = f.reshape(-1, 512); fsq = (f ** 2).sum(1, keepdim=True); d2min = None
            for bk, bsq in zip(self.bank.chunk(8, dim=1), self.bank_sq.chunk(8, dim=1)):
                c = (fsq + bsq - 2 * f @ bk).min(1).values; d2min = c if d2min is None else torch.minimum(d2min, c)
            d = d2min.clamp(min=0).sqrt().reshape(-1, 1, 32, 32)
            m = F.interpolate(d, (S, S), mode="bilinear", align_corners=False)
            m = F.conv2d(self._sym(m, 2), self.kv); m = F.conv2d(self._sym(m, 3), self.kh)
            return m, m.flatten(1).max(1).values
        f = f.reshape(1024, 512)                                                  # fixed batch 1: all-constant shapes (CoreML conversion needs this)
        d2 = (f ** 2).sum(1, keepdim=True) + self.bank_sq - 2 * f @ self.bank         # |a|^2 + |b|^2 - 2ab
        d2min = (-d2).topk(1, dim=1).values.neg()[:, 0] if self.use_topk else d2.min(1).values
        d = d2min.clamp(min=0).sqrt().reshape(1, 1, 32, 32)
        m = F.interpolate(d, (S, S), mode="bilinear", align_corners=False)
        m = F.conv2d(self._sym(m, 2), self.kv); m = F.conv2d(self._sym(m, 3), self.kh)
        score = m.reshape(1, -1).topk(1, dim=1).values[:, 0] if self.use_topk else m.reshape(1, -1).max(1).values
        return m, score
