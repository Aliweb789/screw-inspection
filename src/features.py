"""Patch feature extraction for PatchCore: frozen ImageNet WideResNet50, mid-level layers, local aggregation."""
import numpy as np, torch, torch.nn.functional as F
import torchvision.models as M

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class FeatureExtractor:
    """images (N,S,S,3) uint8 -> patch features (N, h, w, D).

    Why mid-level layers (2 and 3)?  layer1 is generic edges/colour (everything looks alike); layer4 is
    ImageNet-class-specific and spatially coarse (stride 32 -> a 0.3% defect vanishes) and biased to the
    ImageNet task.  layers 2/3 (stride 8/16) hold texture/part-level features at a useful resolution.
    Local neighbourhood aggregation (3x3 average pool): each patch descriptor also sees its neighbours, so a
    patch is described in context and is a little robust to 1-patch misalignment (random screw pose).
    """
    def __init__(self, backbone="wide_resnet50_2", layers=(2, 3), out_dim=1024, pool=3):
        w = {"wide_resnet50_2": M.Wide_ResNet50_2_Weights.IMAGENET1K_V1,
             "resnet18": M.ResNet18_Weights.IMAGENET1K_V1,
             "resnet50": M.ResNet50_Weights.IMAGENET1K_V1}[backbone]
        self.dev = get_device()
        self.net = getattr(M, backbone)(weights=w).to(self.dev).eval()   # frozen: never trained, no grads
        self.layers, self.out_dim, self.pool = tuple(layers), out_dim, pool
        self.mean = torch.tensor(MEAN, device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.dev).view(1, 3, 1, 1)

    def _pool_matrix(self, C):
        """(C, out_dim) matrix equal to adaptive_avg_pool1d(C -> out_dim) (MPS lacks non-divisible adaptive pool)."""
        if getattr(self, "_pm", None) is None or self._pm.shape[0] != C:
            o = self.out_dim; m = torch.zeros(C, o)
            for j in range(o):
                a, b = (j * C) // o, -((-(j + 1) * C) // o)       # floor start, ceil end
                m[a:b, j] = 1.0 / (b - a)
            self._pm = m
        return self._pm

    @torch.no_grad()
    def _batch(self, x):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        feats = {}
        for i, layer in enumerate([n.layer1, n.layer2, n.layer3, n.layer4], 1):
            x = layer(x)
            if i in self.layers: feats[i] = x
            if i == max(self.layers): break
        fs = []
        for i in self.layers:
            f = F.avg_pool2d(feats[i], self.pool, 1, self.pool // 2) if self.pool > 1 else feats[i]  # local aggregation
            fs.append(f)
        h, w = fs[0].shape[-2:]
        fs = [f if f.shape[-2:] == (h, w) else F.interpolate(f, (h, w), mode="bilinear", align_corners=False) for f in fs]
        f = torch.cat(fs, 1)                                    # (B, C, h, w): e.g. 512+1024 = 1536
        B, C = f.shape[:2]
        f = f.permute(0, 2, 3, 1)                                # (B, h, w, C)
        if self.out_dim and self.out_dim < C:                   # adaptive avg pool over channels, as a matmul (only ever reduces)
            f = f @ self._pool_matrix(C).to(f.device)
        return f

    def batches(self, images, bs=16):
        """Yield (B,h,w,D) CPU float32 feature chunks, so callers never hold duplicate copies."""
        for i in range(0, len(images), bs):
            x = torch.from_numpy(images[i:i + bs]).permute(0, 3, 1, 2).float().to(self.dev) / 255.0
            yield self._batch((x - self.mean) / self.std).cpu()

    def __call__(self, images, bs=16):
        return torch.cat(list(self.batches(images, bs)))


class ViTExtractor:
    """DINO ViT patch tokens as PatchCore features (same interface as FeatureExtractor).
    ViTs have no strides/pyramid: every block keeps the same grid (input/16). Early blocks are local/texture-like,
    late blocks global/semantic, so we again take two MID blocks and average-pool 3x3 for neighbourhood context.
    `layers` = 0-based block indices (ViT-S/16 has 12). DINO is self-supervised (no ImageNet labels)."""
    def __init__(self, name="vit_small_patch16_224.dino", blocks=(5, 8), pool=3):
        import timm
        self.dev = get_device(); self.blocks, self.pool = tuple(blocks), pool
        self.net = timm.create_model(name, pretrained=True, dynamic_img_size=True).to(self.dev).eval()
        self.mean = torch.tensor(MEAN, device=self.dev).view(1, 3, 1, 1); self.std = torch.tensor(STD, device=self.dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def _batch(self, x):
        fs = self.net.forward_intermediates(x, indices=list(self.blocks), norm=False, intermediates_only=True, output_fmt="NCHW")
        fs = [F.avg_pool2d(f, self.pool, 1, self.pool // 2) if self.pool > 1 else f for f in fs]
        return torch.cat(fs, 1).permute(0, 2, 3, 1)

    def batches(self, images, bs=16):
        for i in range(0, len(images), bs):
            x = torch.from_numpy(images[i:i + bs]).permute(0, 3, 1, 2).float().to(self.dev) / 255.0
            yield self._batch((x - self.mean) / self.std).cpu()

    def __call__(self, images, bs=16): return torch.cat(list(self.batches(images, bs)))


def make_extractor(backbone, layers, out_dim, pool):
    if backbone.startswith("vit") or "dino" in backbone: return ViTExtractor(backbone, layers, pool)
    return FeatureExtractor(backbone, layers, out_dim, pool)
