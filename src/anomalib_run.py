"""Run in .venv-anomalib. python src/anomalib_run.py patchcore|padim -> results/anomalib/<model>/preds.npz (paths, scores, maps) + timing.json
anomalib is used ONLY as a comparison baseline; metrics are computed afterwards by src/eval.py (main venv)."""
import sys, time, json, warnings
from pathlib import Path
import numpy as np, torch
warnings.filterwarnings("ignore")
from lightning.pytorch import seed_everything
from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.models import Patchcore, Padim

name = sys.argv[1]; out = Path("results/anomalib") / name; out.mkdir(parents=True, exist_ok=True)
seed_everything(0, workers=True)
dm = MVTecAD(root="data/mvtec_screw", category="screw", train_batch_size=16, eval_batch_size=16, num_workers=0)
model = {"patchcore": lambda: Patchcore(backbone="wide_resnet50_2", layers=("layer2", "layer3"), coreset_sampling_ratio=0.1, pre_processor=Patchcore.configure_pre_processor(image_size=(256, 256))),
         "padim": lambda: Padim(backbone="resnet18", layers=["layer1", "layer2", "layer3"])}[name]()
eng = Engine(default_root_dir=str(out), logger=False, enable_progress_bar=False, accelerator="auto", devices=1)
t = time.time(); eng.fit(model, datamodule=dm); t_fit = time.time() - t
dm.setup("test"); t = time.time(); preds = eng.predict(model, dataloaders=dm.test_dataloader()); t_pred = time.time() - t
paths, scores, maps = [], [], []
for b in preds:
    paths += [str(p) for p in b.image_path]; scores += b.pred_score.flatten().tolist(); maps.append(b.anomaly_map.squeeze(1).float().cpu().numpy())
maps = np.concatenate(maps); scores = np.array(scores)
np.savez_compressed(out / "preds.npz", paths=np.array(paths), scores=scores, maps=maps.astype("float16"))
json.dump(dict(model=name, seconds_fit=t_fit, seconds_predict=t_pred, n_test=len(paths), ms_per_image_predict=1000 * t_pred / len(paths), accelerator=str(eng.trainer.strategy.root_device), map_shape=list(maps.shape)), open(out / "timing.json", "w"), indent=1)
print("done", name, f"fit {t_fit:.0f}s predict {t_pred:.0f}s", maps.shape, scores[:5])
