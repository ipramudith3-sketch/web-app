"""INTE 31063 • MobileNetV2 image classification on Streamlit Community Cloud."""
import json
import logging
import os
import threading
from pathlib import Path

# Keras chooses the inference backend on first import.
os.environ["KERAS_BACKEND"] = "openvino"
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

BASE = Path(__file__).resolve().parent
LIMIT_MB = 10
MAX_PIXELS = 24_000_000
logger = logging.getLogger(__name__)

st.set_page_config(page_title="Image classifier | INTE 31063", page_icon="🔍", layout="centered")


@st.cache_resource
def load_assets():
    import keras

    names = json.loads((BASE / "class_names.json").read_text(encoding="utf-8"))
    model = keras.models.load_model(BASE / "model.keras", compile=False, safe_mode=True)
    if model.input_shape[1:] != (224, 224, 3) or model.output_shape[-1] != len(names):
        raise ValueError("Check the input dimensions and class_names.json against model.keras.")
    return model, names, threading.Lock()


def read_image(upload):
    if upload.size > LIMIT_MB * 1024**2:
        raise ValueError("Choose an image smaller than 10 MB.")
    with Image.open(upload, formats=["JPEG", "PNG"]) as source:
        if source.width * source.height > MAX_PIXELS:
            raise ValueError("Choose an image with at most 24 megapixels.")
        oriented = ImageOps.exif_transpose(source)
        if "A" in oriented.getbands() or "transparency" in oriented.info:
            rgba = oriented.convert("RGBA")
            rgb = Image.new("RGB", rgba.size, "white")
            rgb.paste(rgba, mask=rgba.getchannel("A"))
            return rgb
        return oriented.convert("RGB")


def predict(image, model, lock):
    # The saved graph already computes x / 127.5 - 1. Feed raw RGB values.
    resized = image.resize((224, 224), Image.Resampling.BILINEAR)
    batch = np.asarray(resized, dtype=np.float32)[None, ...]
    with lock:
        logits = np.asarray(model.predict(batch, verbose=0)[0], dtype=np.float64)
    if not np.isfinite(logits).all():
        raise ValueError("The model returned an invalid score.")
    # The exported Dense layer is linear. Apply softmax once.
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()


def main():
    st.markdown("""
    <style>
    .block-container {max-width: 860px; padding-top: 4.5rem; padding-bottom: 2rem;}
    .overline {color: #108579; font-size: .8rem; letter-spacing: .12em; font-weight: 700;}
    [data-testid="stProgress"] [role="progressbar"] > div > div {background: #0d9488;}
    </style>
    <div class="overline">INTE 31063 &nbsp; / &nbsp; COMPUTER VISION</div>
    """, unsafe_allow_html=True)
    st.title("Image classifier")
    st.write("Upload a photo to compare the two labels learned by this MobileNetV2 model.")
    upload = st.file_uploader("Choose a JPG or PNG image", type=["jpg", "jpeg", "png"],
                              max_upload_size=LIMIT_MB)
    if upload is None:
        st.caption("Up to 10 MB and 24 megapixels. Grayscale and transparent images are supported.")
    else:
        try:
            image = read_image(upload)
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError, SyntaxError) as err:
            st.warning(str(err) if type(err) is ValueError else
                       "This file could not be read. Choose a valid JPG or PNG image.")
            return

        left, right = st.columns([1, 1], gap="large")
        with left:
            st.subheader("Image preview")
            preview = image.copy()
            preview.thumbnail((760, 760))
            st.image(preview, width="stretch")
            st.caption(f"{image.width:,} × {image.height:,} pixels")
        with right:
            st.subheader("Prediction")
            try:
                with st.spinner("Classifying image…"):
                    model, names, lock = load_assets()
                    scores = predict(image, model, lock)
            except Exception:
                logger.exception("Unable to run image classification")
                st.error("The model could not complete this prediction. Reload the page and try again.")
                return
            best = int(np.argmax(scores))
            st.metric("Predicted class", names[best])
            st.metric("Confidence", f"{scores[best]:.2%}")
            for i in np.argsort(-scores):
                st.progress(float(scores[i]), text=f"{names[i]} · {scores[i]:.2%}")
    st.divider()
    st.markdown("**Model labels** &nbsp; `MY_data` &nbsp; `sample_data`")
    st.caption("These are the two training folder names. Scores compare only these labels and do not measure model accuracy.")


if __name__ == "__main__":
    main()
