"""Deployment-style inference for the fast config: model loaded once, memory bank kept ON the device (the research
path in patchcore.py re-copies the bank every call, which is fine for batches but wasteful for one image at a time).
Returns per-stage timings so the latency report and the demo can show where the time goes."""
import json, time
import numpy as np, torch, torch.nn.functional as F, cv2
from scipy.ndimage import gaussian_filter
from .patchcore import load_model

MODEL, CONFIG = "results/models/screw_L2_256.pt", "results/m6_config.json"


class Detector:
    def __init__(self, device="mps", model=MODEL, config=CONFIG):
        pc = load_model(model, log=lambda *a: None); fx = pc.fx
        self.dev = torch.device(device); fx.dev = self.dev; fx.net.to(self.dev); fx.mean, fx.std = fx.mean.to(self.dev), fx.std.to(self.dev)
        fx._pm = None; self.fx, self.sigma = fx, pc.sigma
        self.bank = pc.bank.to(self.dev); self.size = 256
        self.threshold = json.load(open(config)).get("threshold_default", json.load(open(config))["threshold_val_max"])
        self.cfg = pc.cfg

    def _sync(self):
        if self.dev.type == "mps": torch.mps.synchronize()

    def prepare(self, img):
        """any HxW or HxWx3 uint8 image -> 256x256x3 RGB uint8 (screw images are grayscale 1024^2 -> resized)."""
        if img.ndim == 2: img = np.stack([img] * 3, -1)
        if img.shape[2] == 4: img = img[..., :3]
        return cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)

    @torch.no_grad()
    def __call__(self, img):
        t = {}; c = time.perf_counter
        t0 = c(); x = self.prepare(img); t["preprocess"] = c() - t0
        t0 = c(); xt = torch.from_numpy(x)[None].permute(0, 3, 1, 2).float().to(self.dev) / 255.0
        f = self.fx._batch((xt - self.fx.mean) / self.fx.std); self._sync(); t["backbone"] = c() - t0
        n, h, w, d = f.shape
        t0 = c(); dist = torch.cdist(f.reshape(-1, d), self.bank).min(1).values; self._sync(); t["nn_search"] = c() - t0
        t0 = c(); m = F.interpolate(dist.reshape(1, 1, h, w), (self.size, self.size), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        m = gaussian_filter(m, self.sigma) if self.sigma else m; t["postprocess"] = c() - t0
        t["total"] = sum(t.values())
        return x, m, float(m.max()), t


class CoreMLDetector:
    """Same interface as Detector, backed by the exported CoreML model (src/export_coreml.py). One fused model call, so the
    stage breakdown is just preprocess / model. fp32 + compute units ALL: verified identical to PyTorch on all 160 test images (M7b)."""
    def __init__(self, path="results/models/screw_L2_256_fp32.mlpackage", config=CONFIG, units="ALL"):
        import coremltools as ct
        self.m = ct.models.MLModel(path, compute_units=getattr(ct.ComputeUnit, units)); self.size = 256
        self.threshold = json.load(open(config)).get("threshold_default", json.load(open(config))["threshold_val_max"]); self.dev = type("D", (), {"type": f"coreml-{units.lower()}"})()
        self.prepare = Detector.prepare.__get__(self)

    def __call__(self, img):
        from PIL import Image
        c = time.perf_counter; t = {}
        t0 = c(); x = self.prepare(img); pil = Image.fromarray(x); t["preprocess"] = c() - t0
        t0 = c(); o = self.m.predict({"image": pil}); t["coreml model (backbone+search+smoothing)"] = c() - t0
        m = np.asarray(o["anomaly_map"]).reshape(self.size, self.size); t["total"] = sum(t.values())
        return x, m, float(np.asarray(o["score"]).ravel()[0]), t
