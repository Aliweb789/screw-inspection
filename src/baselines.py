"""Baseline A: convolutional autoencoder.  Baseline B: global pretrained-embedding kNN distance."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import gaussian_filter

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def to_tensor(images):             # uint8 (N,H,W,3) -> float (N,3,H,W) in [0,1]
    return torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0


# ---------------- Baseline A ----------------
class ConvAE(nn.Module):
    """256 -> 8x8 bottleneck (5 stride-2 convs). Latent = latent_ch*8*8 numbers vs 196608 input values."""
    def __init__(self, latent_ch=32):
        super().__init__()
        ch = [3, 32, 64, 128, 128, latent_ch]
        enc, dec = [], []
        for i in range(5):
            enc += [nn.Conv2d(ch[i], ch[i + 1], 4, 2, 1), nn.BatchNorm2d(ch[i + 1]), nn.ReLU(True)]
        enc = enc[:-2]                                           # linear bottleneck
        rch = ch[::-1]
        for i in range(5):
            dec += [nn.ConvTranspose2d(rch[i], rch[i + 1], 4, 2, 1)]
            if i < 4: dec += [nn.BatchNorm2d(rch[i + 1]), nn.ReLU(True)]
        self.enc, self.dec = nn.Sequential(*enc), nn.Sequential(*dec)

    def forward(self, x): return torch.sigmoid(self.dec(self.enc(x)))


def train_ae(images, epochs=60, bs=16, lr=1e-3, latent_ch=32, seed=0, log=print):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = get_device(); model = ConvAE(latent_ch).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr); x = to_tensor(images)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(x), generator=g); tot = 0
        for i in range(0, len(x), bs):
            b = x[perm[i:i + bs]].to(dev); loss = F.mse_loss(model(b), b)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        if ep % 10 == 0 or ep == epochs - 1: log(f"epoch {ep:3d}  train MSE {tot / len(x):.5f}")
    return model


@torch.no_grad()
def ae_maps(model, images, sigma=4):
    """Anomaly map = per-pixel squared reconstruction error (mean over channels), Gaussian smoothed."""
    dev = get_device(); model.eval(); x = to_tensor(images); out = []
    for i in range(0, len(x), 32):
        b = x[i:i + 32].to(dev); out.append(((model(b) - b) ** 2).mean(1).cpu().numpy())
    maps = np.concatenate(out)
    return np.stack([gaussian_filter(m, sigma) for m in maps]) if sigma else maps


# ---------------- Baseline B ----------------
@torch.no_grad()
def global_embed(images, backbone="wide_resnet50_2"):
    """One 2048-d vector per image: ImageNet-pretrained backbone, global average pool of the last stage."""
    import torchvision.models as M
    dev = get_device()
    w = {"wide_resnet50_2": M.Wide_ResNet50_2_Weights.IMAGENET1K_V1, "resnet18": M.ResNet18_Weights.IMAGENET1K_V1}[backbone]
    net = getattr(M, backbone)(weights=w).to(dev).eval(); net.fc = nn.Identity()
    x = (to_tensor(images) - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
    return np.concatenate([net(x[i:i + 16].to(dev)).cpu().numpy() for i in range(0, len(x), 16)]).astype("float32")


def knn_score(train_emb, test_emb, k=1):
    import faiss
    faiss.omp_set_num_threads(1)   # macOS: faiss+torch OpenMP clash segfaults when multi-threaded
    index = faiss.IndexFlatL2(train_emb.shape[1]); index.add(train_emb)
    d, _ = index.search(test_emb, k)
    return np.sqrt(np.maximum(d, 0)).mean(1)       # mean L2 distance to the k nearest good embeddings
