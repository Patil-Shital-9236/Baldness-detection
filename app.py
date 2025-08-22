# app.py
import streamlit as st
import numpy as np
from tensorflow import keras
from PIL import Image
import cv2
from tensorflow.keras.applications.vgg16 import preprocess_input

from gradcam import build_gradcam_model, make_gradcam_heatmap, overlay_gradcam_on_image

st.set_page_config(page_title="Baldness Detector", page_icon="🧑‍🦲")
st.title("Baldness Detector (VGG16)")
st.write("Upload a portrait image. The model predicts **bald** vs **non-bald** and shows Grad-CAM.")

@st.cache_resource
def load_model(path):
    return keras.models.load_model(path)

# --- Inputs ---
model_path = st.text_input("Model path", "models/vgg16_baldness.h5")
uploaded = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"])
alpha = st.slider("Grad-CAM transparency", 0.0, 1.0, 0.45, 0.05)

if uploaded and model_path:
    try:
        model = load_model(model_path)
        img = Image.open(uploaded).convert("RGB")
        img_resized = img.resize((model.input_shape[1], model.input_shape[2]))
        img_array = np.array(img_resized).astype(np.float32)
        img_preprocessed = preprocess_input(np.expand_dims(img_array, axis=0))

        # --- Prediction ---
        prob = float(model.predict(img_preprocessed, verbose=0).ravel()[0])
        label = "Non-Bald" if prob >= 0.5 else "Bald"

        st.subheader(f"Prediction: {label}")
        st.write("**")

        # --- Grad-CAM ---
        try:
            grad_model = build_gradcam_model(model)
            heatmap = make_gradcam_heatmap(img_preprocessed, grad_model)

            bgr = cv2.cvtColor(img_array.astype(np.uint8), cv2.COLOR_RGB2BGR)
            overlay = overlay_gradcam_on_image(bgr, heatmap, alpha=alpha)

            st.image([img_resized, Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))],
                     caption=["Input", "Grad-CAM overlay"], width=320)
        except Exception as e:
            # st.error(f"Error generating Grad-CAM: {e}")
            i=0


    except Exception as e:
        # st.error(f"Error processing the image: {e}")
        j=0
