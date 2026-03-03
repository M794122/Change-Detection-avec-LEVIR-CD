import os
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from scipy import ndimage

# ===============================
# PARAMÈTRES
# ===============================
IMG_SIZE = 256
WEIGHTS_PATH = "siamese_unet.weights.h5"

st.set_page_config(page_title="Change Detection", layout="wide")
st.title("🔍 Siamese U-Net – Change Detection avec interprétation intelligente")

st.markdown(
    "Cette application permet de détecter et interpréter automatiquement "
    "les changements entre deux images temporelles."
)

st.divider()

# ===============================
# MODEL ARCHITECTURE
# ===============================
def conv_block(x, filters):
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    return x


def build_siamese_unet():
    input_a = tf.keras.layers.Input((IMG_SIZE, IMG_SIZE, 3))
    input_b = tf.keras.layers.Input((IMG_SIZE, IMG_SIZE, 3))

    c1a = conv_block(input_a, 64)
    c1b = conv_block(input_b, 64)

    diff_ab = tf.keras.layers.Subtract()([c1a, c1b])
    diff_ba = tf.keras.layers.Subtract()([c1b, c1a])

    diff_pos = tf.keras.layers.ReLU()(diff_ab)
    diff_neg = tf.keras.layers.ReLU()(diff_ba)

    diff1 = tf.keras.layers.Add()([diff_pos, diff_neg])
    p1 = tf.keras.layers.MaxPooling2D()(diff1)

    c2 = conv_block(p1, 128)
    p2 = tf.keras.layers.MaxPooling2D()(c2)

    c3 = conv_block(p2, 256)

    u1 = tf.keras.layers.UpSampling2D()(c3)
    u1 = tf.keras.layers.Concatenate()([u1, c2])
    c4 = conv_block(u1, 128)

    u2 = tf.keras.layers.UpSampling2D()(c4)
    u2 = tf.keras.layers.Concatenate()([u2, diff1])
    c5 = conv_block(u2, 64)

    output = tf.keras.layers.Conv2D(1, 1, activation="sigmoid")(c5)

    return tf.keras.Model(
        inputs=[input_a, input_b],
        outputs=output,
        name="Siamese_UNet_Change_Detection"
    )

# ===============================
# LOAD MODEL
# ===============================
@st.cache_resource
def load_model():
    if not os.path.exists(WEIGHTS_PATH):
        st.error(f"❌ Fichier '{WEIGHTS_PATH}' introuvable.")
        st.stop()

    model = build_siamese_unet()
    model.load_weights(WEIGHTS_PATH)
    return model


model = load_model()

# ===============================
# PREPROCESSING
# ===============================
def preprocess_image(img):
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img) / 255.0
    return img.astype(np.float32)

# ===============================
# METRICS
# ===============================
def compute_change_metrics(mask):
    binary = (mask > 0.5).astype(np.uint8)
    change_ratio = binary.mean() * 100
    labeled, num_regions = ndimage.label(binary)

    if num_regions > 0:
        areas = ndimage.sum(binary, labeled, range(1, num_regions + 1))
        continuity = float(np.max(areas) / np.sum(binary))
    else:
        continuity = 0.0

    return {
        "change_ratio": float(change_ratio),
        "num_regions": int(num_regions),
        "continuity": continuity
    }

# ===============================
# INTERPRETATION
# ===============================
def generate_interpretation(m):
    text = []

    if m["continuity"] > 0.6:
        text.append(
            "Le masque de changement met en évidence des zones continues et structurées, "
            "indiquant une transformation cohérente du terrain."
        )
    else:
        text.append(
            "Les changements détectés sont fragmentés et dispersés, "
            "ce qui suggère des variations limitées ou progressives."
        )

    text.append(
        f"La surface modifiée est estimée à {m['change_ratio']:.2f} % de la zone analysée."
    )

    if m["change_ratio"] > 20 and m["continuity"] > 0.6:
        text.append(
            "Les caractéristiques observées sont compatibles avec une intervention "
            "humaine significative (construction, démolition, terrassement)."
        )
    elif m["change_ratio"] < 5:
        text.append(
            "Le faible niveau de changement observé est compatible avec des "
            "variations naturelles ou saisonnières."
        )

    text.append(
        "Cette interprétation repose uniquement sur l’analyse visuelle des images "
        "et doit être confirmée par des données contextuelles supplémentaires."
    )

    return "\n\n".join(text)

# ===============================
# UI – UPLOAD & PREVIEW
# ===============================
st.subheader("📤 Chargement des images")

col1, col2 = st.columns(2)

with col1:
    img1_file = st.file_uploader("Image AVANT", type=["png", "jpg", "jpeg"])

with col2:
    img2_file = st.file_uploader("Image APRÈS", type=["png", "jpg", "jpeg"])

if img1_file and img2_file:
    img1_raw = Image.open(img1_file).convert("RGB")
    img2_raw = Image.open(img2_file).convert("RGB")

    st.markdown("### 🖼️ Aperçu des images")
    col1, col2 = st.columns(2)

    with col1:
        st.image(img1_raw, caption="Image AVANT", use_container_width=True)

    with col2:
        st.image(img2_raw, caption="Image APRÈS", use_container_width=True)

    st.divider()

    # ===============================
    # RUN BUTTON
    # ===============================
    if st.button("🚀 Lancer la détection de changement"):
        img1 = preprocess_image(img1_raw)
        img2 = preprocess_image(img2_raw)

        pred = model.predict(
            [np.expand_dims(img1, 0), np.expand_dims(img2, 0)]
        )[0, :, :, 0]

        metrics = compute_change_metrics(pred)
        interpretation = generate_interpretation(metrics)

        st.subheader("🗺️ Résultats de la détection")

        col1, col2 = st.columns(2)

        with col1:
            st.image(pred, clamp=True, caption="Masque de changement")

        with col2:
            overlay = (img2 * 255).astype(np.uint8)
            overlay[pred > 0.5] = [255, 0, 0]
            st.image(overlay, caption="Overlay (changement en rouge)")

        st.divider()

        st.subheader("🧠 Interprétation automatique")
        st.write(interpretation)

        st.subheader("📊 Indicateurs quantitatifs")
        col1, col2, col3 = st.columns(3)
        col1.metric("Surface modifiée", f"{metrics['change_ratio']:.2f} %")
        col2.metric("Nombre de régions", metrics["num_regions"])
        col3.metric("Continuité", f"{metrics['continuity']:.2f}")
