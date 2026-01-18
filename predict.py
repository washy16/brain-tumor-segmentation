import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import tensorflow as tf

# -----------------------------
# CONFIGURATION
# -----------------------------
MODEL_PATH = "model/unet_model.keras"
IMG_SIZE = 256
TEST_IMAGE_PATH = "data/images/img_0.png"  # change ici pour tester une autre image

# -----------------------------
# CHARGEMENT DU MODELE
# -----------------------------
print("Chargement du modèle...")
model = tf.keras.models.load_model(MODEL_PATH)

# -----------------------------
# CHARGEMENT DE L'IMAGE
# -----------------------------
img = Image.open(TEST_IMAGE_PATH).convert("L")
original_size = img.size  # pour redimensionner le masque final
img_resized = img.resize((IMG_SIZE, IMG_SIZE))
img_array = np.array(img_resized) / 255.0
img_array = np.expand_dims(img_array, axis=(0, -1))  # (1, H, W, 1)

# -----------------------------
# PREDICTION
# -----------------------------
pred_mask = model.predict(img_array)[0, :, :, 0]  # enlever batch et channel
pred_mask = (pred_mask > 0.5).astype(np.uint8) * 255  # seuil 0.5
pred_mask = Image.fromarray(pred_mask).resize(original_size)

# -----------------------------
# AFFICHAGE
# -----------------------------
plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.title("Image IRM")
plt.imshow(img, cmap="gray")
plt.axis("off")

plt.subplot(1,2,2)
plt.title("Masque prédit")
plt.imshow(pred_mask, cmap="gray")
plt.axis("off")

plt.show()

