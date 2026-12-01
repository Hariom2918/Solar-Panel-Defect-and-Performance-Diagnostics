
import json, time, sys
import numpy as np, cv2, pandas as pd, streamlit as st
from PIL import Image
from ultralytics import YOLO

CFG = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "app_config.json"))
DISCLAIMER = ("Educational prototype from a university project. It is NOT a certified inspection, "
              "maintenance or safety tool. Always confirm findings with a qualified technician.")

def image_stats(arr):
    gray = arr.mean(2); sat = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)[..., 1]
    return {"mean_gray": float(gray.mean()), "std_gray": float(gray.std()), "mean_saturation": float(sat.mean()),
            "aspect": arr.shape[1] / arr.shape[0]}

def domain_check(arr, d):
    s = image_stats(arr); msgs = []
    for k in ["mean_gray", "std_gray", "mean_saturation"]:
        mu, sd = d[k]
        if abs(s[k] - mu) > 3 * max(sd, 1e-6):
            msgs.append(f"{k} = {s[k]:.1f} is far from the training data ({mu:.1f} +/- {sd:.1f}).")
    if not (0.8 * d["aspect_min"] <= s["aspect"] <= 1.2 * d["aspect_max"]):
        msgs.append(f"aspect ratio {s['aspect']:.2f} is outside the training range.")
    return msgs, s

@st.cache_resource
def load_model(path):
    return YOLO(path)

st.set_page_config(page_title="Solar PV defect detection - demo", layout="wide")
st.title("Solar panel defect detection (demo)")
st.warning(DISCLAIMER)
if not CFG["models"]:
    st.error("No trained detector found. Train Track A or B in the notebook first."); st.stop()
name = st.sidebar.selectbox("Detector", list(CFG["models"]))
M = CFG["models"][name]
conf = st.sidebar.slider("Confidence threshold (default chosen on validation)", 0.05, 0.95, float(M["default_conf"]), 0.05)
st.sidebar.write("Held-out test metrics of this model:", {k: round(v, 3) for k, v in M["test_metrics"].items() if not k.startswith("speed")})
up = st.file_uploader("Upload a solar panel image", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
if up is not None:
    img = Image.open(up).convert("RGB"); arr = np.asarray(img)
    msgs, stats = domain_check(arr, M["domain"])
    if msgs:
        st.error("OUTSIDE SUPPORTED DOMAIN - results are unreliable:\n\n- " + "\n- ".join(msgs))
    model = load_model(M["weights"])
    t0 = time.perf_counter(); r = model.predict(img, conf=conf, imgsz=M["imgsz"], verbose=False)[0]; dt = (time.perf_counter() - t0) * 1000
    c1, c2 = st.columns([3, 2])
    c1.image(r.plot()[:, :, ::-1], caption=f"{len(r.boxes)} detections | inference {dt:.0f} ms", use_container_width=True)
    rows = [{"class": r.names[int(c)], "confidence": round(float(s), 3), "box (x1,y1,x2,y2)": [round(float(v)) for v in b]}
            for b, c, s in zip(r.boxes.xyxy.cpu(), r.boxes.cls.cpu(), r.boxes.conf.cpu())]
    c2.subheader("Detections"); c2.dataframe(pd.DataFrame(rows) if rows else pd.DataFrame({"result": ["no defect detected above threshold"]}))
    c2.caption(f"Inference time: {dt:.0f} ms (includes pre/post-processing).")
    if not rows:
        c2.info("No detection does not prove the panel is defect-free.")
