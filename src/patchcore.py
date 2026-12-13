"""PatchCore from scratch (Roth et al., CVPR 2022): memory bank of normal patch features + nearest-neighbour distance."""
import time, numpy as np, torch, torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from .features import make_extractor, get_device


def greedy_coreset(P, m, seed=0, log=print):
    """Approximate k-center greedy: repeatedly add the point farthest from the already-selected set, so the
    subset covers the feature space (min-max coverage) instead of mirroring dense regions as random sampling would.
    P: (n, k) tensor on the compute device, features ALREADY random-projected to k=128 dims (cheap distances,
    approximately preserved - Johnson-Lindenstrauss). Returns m indices."""
    g = torch.Generator().manual_seed(seed); n = len(P)
    sel = torch.empty(m, dtype=torch.long); sel[0] = int(torch.randint(n, (1,), generator=g))
    n2 = (P ** 2).sum(1)                       # |a-b|^2 = |a|^2 + |b|^2 - 2 a.b : one mat-vec per step (10x faster
    mind = n2 + n2[sel[0]] - 2 * (P @ P[sel[0]]); t = time.time()   # than materialising P - P[j] on Apple GPU)
    for i in range(1, m):
        j = int(torch.argmax(mind)); sel[i] = j
        mind = torch.minimum(mind, n2 + n2[j] - 2 * (P @ P[j]))
        if i % 5000 == 0: log(f"  coreset {i:,}/{m:,}  ({time.time() - t:.0f}s)")
    return sel


def nn_dist(bank, q, backend="torch", chunk=None):
    """Distance from each query patch to its nearest bank patch (k=1)."""
    if backend == "faiss":   # NOT safe inside a torch process on macOS (libomp clash); see src/faiss_check.py
        import faiss; faiss.omp_set_num_threads(1)
        idx = faiss.IndexFlatL2(bank.shape[1]); idx.add(bank.numpy())
        d, _ = idx.search(q.numpy(), 1); return torch.from_numpy(np.sqrt(np.maximum(d[:, 0], 0)))
    dev = get_device(); b = bank.to(dev); out = []
    chunk = chunk or int(max(64, min(4096, 2.5e8 // len(bank))))   # keep the (chunk x bank) distance matrix ~1 GB
    for i in range(0, len(q), chunk):
        out.append(torch.cdist(q[i:i + chunk].to(dev), b).min(1).values.cpu())
    return torch.cat(out)


class PatchCore:
    def __init__(self, backbone="wide_resnet50_2", layers=(2, 3), out_dim=1024, coreset=0.1, pool=3,
                 sigma=4, backend="torch", seed=0, log=print):
        self.fx = make_extractor(backbone, layers, out_dim, pool)
        self.coreset, self.sigma, self.backend, self.seed, self.log = coreset, sigma, backend, seed, log
        self.cfg = dict(backbone=backbone, layers=tuple(layers), out_dim=out_dim, coreset=coreset, pool=pool, sigma=sigma, backend=backend, seed=seed)
        self.bank = None

    def fit(self, images, proj_dim=128):
        t = time.time(); dev = get_device(); g = torch.Generator().manual_seed(self.seed); bs = 16
        X, P, pos, R = None, [], 0, None
        for f in self.fx.batches(images, bs):                      # lean: fill one preallocated matrix
            B, h, w, d = f.shape
            if X is None:
                self.grid = (h, w); X = torch.empty(len(images) * h * w, d)
                R = (torch.randn(d, proj_dim, generator=g) / proj_dim ** 0.5).to(dev)
            f = f.reshape(-1, d); X[pos:pos + len(f)] = f; pos += len(f)
            P.append(f.to(dev) @ R)                                # 128-d copy kept on GPU for the coreset only
        self.n_full = len(X); self.log(f"patch features: {len(images)} imgs -> {len(X):,} patches x {X.shape[1]}d ({X.numel() * 4 / 1e9:.2f} GB)")
        t_feat = time.time() - t; t = time.time()
        if self.coreset < 1:
            sel = greedy_coreset(torch.cat(P), int(len(X) * self.coreset), self.seed, self.log); self.bank = X[sel].contiguous()
        else:
            self.bank = X
        del P
        self.log(f"memory bank: {len(self.bank):,} x {X.shape[1]}d = {self.bank.numel() * 4 / 1e6:.0f} MB "
                 f"(features {t_feat:.1f}s, coreset {time.time() - t:.1f}s)")
        return self

    def score(self, images, bs=16):
        """Returns (maps (N,S,S) float32, image_scores (N,)). Anomaly map: per-patch NN distance on the h x w grid,
        bilinearly upsampled to image size, Gaussian-smoothed (sigma px) because each patch's score is blocky and
        true defects are spatially coherent. Image score = MAX of the map: one anomalous patch is enough to reject
        the part (mean/percentile would dilute a tiny defect with the normal background)."""
        S = images.shape[1]; maps = []
        for f in self.fx.batches(images, bs):
            n, h, w, d = f.shape
            dist = nn_dist(self.bank, f.reshape(-1, d), self.backend).reshape(n, 1, h, w)
            maps.append(F.interpolate(dist, (S, S), mode="bilinear", align_corners=False)[:, 0].numpy())
        maps = np.concatenate(maps)
        if self.sigma: maps = np.stack([gaussian_filter(m, self.sigma) for m in maps])
        return maps, maps.reshape(len(maps), -1).max(1)


def save_model(pc, path):
    """Persist the memory bank + config (the 'model' of PatchCore is just the bank; the backbone is pretrained and frozen)."""
    import os; os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict(bank=pc.bank, grid=pc.grid, cfg=pc.cfg), path)


def load_model(path, log=print):
    d = torch.load(path); pc = PatchCore(log=log, **d["cfg"]); pc.bank, pc.grid = d["bank"], d["grid"]; return pc
