"""
Run with:
    streamlit run app.py
"""

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas
from torchvision import transforms

from data import NORMALIZE_MEAN, NORMALIZE_STD
from model import CharCNN
from segment import segment_characters

st.set_page_config(page_title="Handwritten Character Recognition", page_icon="✍️", layout="centered")

_TO_TENSOR = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
])


# ---------------------------------------------------------------------------
# Model loading (cached so it only happens once per session, not per rerun)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model(checkpoint_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)

    model = CharCNN(num_classes=ckpt["num_classes"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return model, ckpt["class_names"], device


# ---------------------------------------------------------------------------
# Preprocessing: PIL image -> normalized (1, 1, 28, 28) tensor
# ---------------------------------------------------------------------------
def preprocess_single(img: Image.Image, invert_if_light_bg: bool = True):
    img = img.convert("L")

    if invert_if_light_bg and img.getpixel((0, 0)) > 128:
        img = ImageOps.invert(img)

    img = img.resize((28, 28), Image.LANCZOS)
    return _TO_TENSOR(img).unsqueeze(0), img


def predict_one(model, class_names, device, tensor: torch.Tensor, topk: int = 3):
    with torch.no_grad():
        logits = model(tensor.to(device))
        probs = torch.softmax(logits, dim=1).squeeze(0)

    topk_result = torch.topk(probs, k=min(topk, len(class_names)))
    return [(class_names[idx], p.item()) for idx, p in zip(topk_result.indices.tolist(), topk_result.values)]


def predict_sequence(model, class_names, device, img: Image.Image, invert_if_light_bg: bool = True):
  
    crops = segment_characters(img, invert_if_light_bg=invert_if_light_bg)
    results = []
    for crop in crops:
        tensor = _TO_TENSOR(crop).unsqueeze(0)
        top1 = predict_one(model, class_names, device, tensor, topk=1)[0]
        results.append(top1)

    joined = "".join(label for label, _ in results)
    return crops, results, joined


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("✍️ Handwritten Character Recognition")
st.caption("CNN trained on MNIST/EMNIST — draw or upload characters to see the model's predictions.")

checkpoint_path = st.sidebar.text_input("Checkpoint path", value="checkpoints/best_model.pt")

try:
    model, class_names, device = load_model(checkpoint_path)
    st.sidebar.success(f"Model loaded ({len(class_names)} classes) on {device}")
except FileNotFoundError:
    st.sidebar.error(f"Checkpoint not found at '{checkpoint_path}'. Train a model first with train.py.")
    st.stop()

mode = st.sidebar.radio(
    "Mode",
    ["Single character", "Multiple characters"],
    help="'Multiple characters' segments the image into separate characters "
         "before classifying each one. Works best when characters don't touch or overlap.",
)

tab_draw, tab_upload = st.tabs(["🖌️ Draw", "📁 Upload"])

# --- Draw tab -----------------------------------------------------------
with tab_draw:
    if mode == "Single character":
        st.write("Draw a single character below, then click **Predict**.")
    else:
        st.write("Draw one or more characters with gaps between them, then click **Predict**.")

    canvas_result = st_canvas(
        fill_color="white",
        stroke_width=18,
        stroke_color="white",
        background_color="black",
        height=280,
        width=560 if mode == "Multiple characters" else 280,
        drawing_mode="freedraw",
        key=f"canvas_{mode}",  # separate canvas state per mode, avoids stale-size issues
    )

    predict_clicked = st.button("Predict", key="predict_draw")

    if predict_clicked:
        if canvas_result.image_data is None:
            st.warning("Draw something first!")
        else:
            rgb = canvas_result.image_data[:, :, :3].astype(np.uint8)
            img = Image.fromarray(rgb)

            if mode == "Single character":
                tensor, preview = preprocess_single(img, invert_if_light_bg=False)
                results = predict_one(model, class_names, device, tensor)

                c1, c2 = st.columns(2)
                with c1:
                    st.image(preview.resize((140, 140)), caption="What the model sees (28x28)")
                with c2:
                    st.subheader(f"Prediction: '{results[0][0]}'")
                    for label, p in results:
                        st.write(f"**{label}** — {p * 100:.2f}%")
                        st.progress(p)
            else:
                crops, results, joined = predict_sequence(model, class_names, device, img, invert_if_light_bg=False)

                if not crops:
                    st.warning("No characters detected — draw something first!")
                else:
                    st.subheader(f"Prediction: \"{joined}\"")
                    cols = st.columns(len(crops))
                    for col, crop, (label, conf) in zip(cols, crops, results):
                        with col:
                            st.image(crop.resize((80, 80)), caption=f"'{label}' ({conf*100:.0f}%)")

# --- Upload tab -----------------------------------------------------------
with tab_upload:
    if mode == "Single character":
        st.write("Upload a photo or scan of a single handwritten character.")
    else:
        st.write("Upload a photo or scan containing multiple handwritten characters with visible gaps between them.")

    uploaded_file = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        st.image(img, caption="Uploaded image", width=200)

        if st.button("Predict", key="predict_upload"):
            if mode == "Single character":
                tensor, preview = preprocess_single(img, invert_if_light_bg=True)
                results = predict_one(model, class_names, device, tensor)

                c1, c2 = st.columns(2)
                with c1:
                    st.image(preview.resize((140, 140)), caption="What the model sees (28x28)")
                with c2:
                    st.subheader(f"Prediction: '{results[0][0]}'")
                    for label, p in results:
                        st.write(f"**{label}** — {p * 100:.2f}%")
                        st.progress(p)
            else:
                crops, results, joined = predict_sequence(model, class_names, device, img, invert_if_light_bg=True)

                if not crops:
                    st.warning("No characters detected in this image.")
                else:
                    st.subheader(f"Prediction: \"{joined}\"")
                    cols = st.columns(len(crops))
                    for col, crop, (label, conf) in zip(cols, crops, results):
                        with col:
                            st.image(crop.resize((80, 80)), caption=f"'{label}' ({conf*100:.0f}%)")

st.sidebar.markdown("---")
st.sidebar.caption(
    "Tip: leave clear gaps between characters in 'Multiple characters' mode — "
    "touching/overlapping strokes will be read as a single character."
)