"""M7 Gradio demo: upload a screw photo -> anomaly heatmap, score, verdict, per-stage latency.
   python src/demo.py            (serves on http://127.0.0.1:7860, local only)
   python src/demo.py --selftest (runs the function on examples, no server)
Model: WRN50 layer 2, 256 px, 10% coreset, trained on MVTec screw GOOD images only. It only works for THIS part, on THIS kind
of background, and its threshold is the 95th percentile of out-of-fold good scores (EXPERIMENTS.md M11; was max of 20 good images in M6). The 'simulate' dropdown reproduces the
M6 stress tests so you can watch it fail."""
import sys, glob, argparse
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.infer import Detector, CoreMLDetector
from src import perturb as P

ROOT = Path("data/mvtec_screw/screw/test")
det = None            # PyTorch detector (also supplies the threshold)
dets = {}             # backend name -> detector
BACKENDS = []
SIM = ["none", "blur (sigma 1)", "noise (sd 10)", "brightness x1.4", "lamp gradient 0.4", "camera shift 8 px", "rotate 15 deg", "background: dark", "background: texture"]


def simulate(img, how):
    x = img[None]; m = np.zeros(img.shape[:2], bool)[None]
    if how == "blur (sigma 1)": return P.blur(x, 1)[0]
    if how == "noise (sd 10)": return P.noise(x, 10)[0]
    if how == "brightness x1.4": return P.gain(x, 1.4)[0]
    if how == "lamp gradient 0.4": return P.lamp_gradient(x, 0.4)[0]
    if how == "camera shift 8 px": return P.shift(x, m, int(8 * img.shape[0] / 256))[0][0]
    if how == "rotate 15 deg": return P.rotate(x, m, 15)[0][0]
    if how == "background: dark": return P.swap_background(x, "dark")[0]
    if how == "background: texture": return P.swap_background(x, "texture")[0]
    return img


def inspect(img, thr, how, backend=None):
    d = dets.get(backend) or det
    if img is None: return None, "Upload or pick an image", None
    if img.ndim == 2: img = np.stack([img] * 3, -1)
    img = img[..., :3].astype(np.uint8)
    img = simulate(cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA), how)
    x, m, score, t = d(img)
    vmax = 2 * det.threshold                                                  # FIXED colour scale: same colour = same distance on every image
    heat = cv2.applyColorMap((255 * np.clip(m / vmax, 0, 1)).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    over = cv2.addWeighted(x, 0.55, heat, 0.45, 0); over = cv2.resize(over, (512, 512), interpolation=cv2.INTER_LINEAR)
    y, xx = np.unravel_index(np.argmax(m), m.shape); cv2.drawMarker(over, (int(xx * 2), int(y * 2)), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
    bad = score > thr; margin = (score - thr) / thr * 100
    verdict = f"{'DEFECT SUSPECTED' if bad else 'looks OK'}  |  score {score:.3f} vs threshold {thr:.3f} ({margin:+.0f}%)"
    if how != "none": verdict += f"  |  SIMULATED: {how} (the model was never trained for this)"
    if abs(margin) < 10: verdict += "  |  borderline: within 10% of the threshold, do not trust either way"
    lat = [[k, f"{1000 * v:.1f} ms"] for k, v in t.items()]
    return over, verdict, lat


def build():
    import gradio as gr
    ex = sorted(glob.glob(str(ROOT / "good" / "00[0-2].png")))[:3]
    for d in ("scratch_head", "scratch_neck", "thread_side", "thread_top", "manipulated_front"): ex += sorted(glob.glob(str(ROOT / d / "00[0-1].png")))[:1]
    with gr.Blocks(title="Screw inspection (PatchCore from scratch)") as demo:
        gr.Markdown("## Screw anomaly inspection (PatchCore, trained on good screws only)\nSingle part type, single setup. Not a certified inspection system.")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(label="screw photo", type="numpy", height=360)
                thr = gr.Slider(0.8, 2.0, value=det.threshold, step=0.005, label=f"decision threshold (default {det.threshold:.3f} = 95th percentile of out-of-fold good scores (old M6 value 1.191 = max of 20 images, ~99th pct); lower = catches more defects, more false alarms)")
                how = gr.Dropdown(SIM, value="none", label="simulate a real-world change (reproduces the M6 stress tests)")
                backend = gr.Radio(BACKENDS, value=BACKENDS[0], label="inference backend (same model, same scores; see EXPERIMENTS.md M7b/M7c)")
                btn = gr.Button("Inspect", variant="primary")
            with gr.Column():
                out = gr.Image(label="anomaly map (fixed colour scale, + = hottest point)", height=360)
                verdict = gr.Textbox(label="verdict", lines=2)
                lat = gr.Dataframe(headers=["stage", "time"], label="latency, batch 1 (per stage; the CoreML model is one fused call)", interactive=False)
        gr.Examples(ex, inp, label="examples from the MVTec test set (first 3 are good, then one of each defect type)")
        for ev in (btn.click, inp.change, thr.release, how.change, backend.change): ev(inspect, [inp, thr, how, backend], [out, verdict, lat])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--device", default="mps"); ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args(); det = Detector(a.device); dets["pytorch-" + a.device] = det
    if Path("results/models/screw_L2_256_fp32.mlpackage").exists(): dets["coreml (fp32, all units)"] = CoreMLDetector()
    else: print("CoreML model not found: run python src/export_coreml.py to enable that backend")
    BACKENDS = list(reversed(dets))      # CoreML first when available
    for d_ in dets.values(): d_(np.full((256, 256, 3), 180, np.uint8)); d_(np.full((256, 256, 3), 180, np.uint8))   # warm-up: first call is 3-10x slower
    if a.selftest:
        for f in sorted(glob.glob(str(ROOT / "good" / "00[0-2].png"))) + sorted(glob.glob(str(ROOT / "thread_top" / "00[0-2].png"))):
            img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB); 
            for b in dets: o, v, l = inspect(img, det.threshold, "none", b); print(b, Path(f).parent.name, Path(f).name, "->", v[:60], "|", l[-1][1])
        for b in dets: o, v, l = inspect(img, det.threshold, "blur (sigma 1)", b); print(b, "blur:", v[:70])
    else: build().launch(server_name="127.0.0.1", server_port=a.port)
