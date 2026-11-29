# app.py: Streamlit demo for pneumonia detection with Grad-CAM (research prototype, NOT a medical device)
import numpy as np, cv2, torch, torch.nn.functional as F, timm, streamlit as st
from PIL import Image

st.set_page_config(page_title="Pneumonia CXR classifier", page_icon="🫁", layout="wide")
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

@st.cache_resource
def load(path="outputs/checkpoints/best_model.pt"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = timm.create_model(ck["timm_id"], pretrained=False, num_classes=2); m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck

def preprocess(img, size, clahe):
    g = np.array(img.convert("L")); h, w = g.shape; s = min(h, w)
    g = g[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]          # centre crop (as MedMNIST)
    g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)
    if clahe: g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    x = torch.from_numpy(g).float().div(255).unsqueeze(0).repeat(3, 1, 1)
    return g, ((x - MEAN) / STD).unsqueeze(0)

def gradcam(model, x):
    layer = next(getattr(model, n) for n in ["layer4", "conv_head", "features"] if hasattr(model, n))
    store = {}
    def fwd(m, i, o):
        store["a"] = o; o.register_hook(lambda g: store.__setitem__("g", g))
    h1 = layer.register_forward_hook(fwd)
    x = x.clone().requires_grad_(True); out = model(x); out[0, 1].backward()
    h1.remove()
    cam = F.relu((store["g"].mean((2, 3), keepdim=True) * store["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear")[0, 0].detach().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return torch.softmax(out, 1)[0, 1].item(), cam

st.title("🫁 Pneumonia detection from chest X-rays")
st.warning("Research prototype for a university coursework. It is NOT a medical device and must not be used for diagnosis.")
model, ck = load()
st.caption(f"Model: {ck['name']} · test AUC {ck['test_auc']:.3f} · decision threshold {ck['threshold']:.2f} (tuned on validation)")
f = st.file_uploader("Upload a frontal chest X-ray (PNG/JPG)", type=["png", "jpg", "jpeg"])
if f:
    g, x = preprocess(Image.open(f), ck["img_size"], ck["clahe"])
    p, cam = gradcam(model, x)
    c1, c2, c3 = st.columns(3)
    c1.image(g, caption="Pre-processed input", clamp=True)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    c2.image((0.6 * np.stack([g] * 3, -1) + 0.4 * heat).astype(np.uint8), caption="Grad-CAM (red = most important)")
    label = "PNEUMONIA suspected" if p >= ck["threshold"] else "No pneumonia detected"
    c3.metric("Probability of pneumonia", f"{100 * p:.1f}%"); c3.subheader(label)
    c3.progress(min(max(p, 0.0), 1.0))
    st.info("Interpretation: the heat-map shows which regions most increased the pneumonia score. "
            "Attention outside the lungs suggests the prediction may be unreliable.")
