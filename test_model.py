import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

print("1️⃣ Début du script")

import tensorflow as tf
import numpy as np
from PIL import Image
import builtins
import keras

print("2️⃣ Imports OK")

# Autoriser Lambda
builtins.tf = tf
keras.config.enable_unsafe_deserialization()

print("3️⃣ Chargement du modèle...")

model = tf.keras.models.load_model(
    "siamese_resnet50_levir1.keras",
    compile=False,
    safe_mode=False
)

print("4️⃣ Modèle chargé")

print("5️⃣ Chargement image...")

img = Image.open("train_10.png").resize((224, 224))
x = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)

print("6️⃣ Image préparée :", x.shape)

print("7️⃣ Début prédiction (cela peut prendre du temps)...")

# 🔴 PRÉDICTION
y = model([x, x], training=False)

print("8️⃣ Prédiction terminée")

print("9️⃣ Résultat brut :", y)
print("🔟 Résultat numpy :", y.numpy())

print("✅ FIN DU SCRIPT")
