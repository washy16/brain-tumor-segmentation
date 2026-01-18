import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import tensorflow as tf

# -----------------------------
# CONFIGURATION
# -----------------------------
MODEL_PATH = "model/unet_model.keras"
IMAGE_DIR = "data/images"
OUTPUT_DIR = "predicted_masks"
IMG_SIZE = 256

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# CHARGEMENT DU MODELE
# -----------------------------
print("Chargement du modèle...")
model = tf.keras.models.load_model(MODEL_PATH)


# -----------------------------
# FONCTION POUR PRÉDIRE UNE IMAGE
# -----------------------------
def predict_mask(image_path):
    img = Image.open(image_path).convert("L")
    original_size = img.size
    img_resized = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=(0, -1))

    pred = model.predict(img_array)[0, :, :, 0]
    pred_mask = (pred > 0.5).astype(np.uint8) * 255
    pred_mask = Image.fromarray(pred_mask).resize(original_size)

    return pred_mask


# -----------------------------
# BATCH PREDICTION
# -----------------------------
image_files = sorted(os.listdir(IMAGE_DIR))
for i, img_file in enumerate(image_files):
    img_path = os.path.join(IMAGE_DIR, img_file)
    mask_pred = predict_mask(img_path)
    mask_pred.save(os.path.join(OUTPUT_DIR, f"mask_{i}.png"))

print(f"✅ Tous les masques prédites sont sauvegardés dans '{OUTPUT_DIR}'")

# -----------------------------
# OPTIONNEL : afficher les 3 premiers
# -----------------------------
plt.figure(figsize=(12, 8))
for i in range(min(3, len(image_files))):
    img = Image.open(os.path.join(IMAGE_DIR, image_files[i]))
    mask = Image.open(os.path.join(OUTPUT_DIR, f"mask_{i}.png"))

    plt.subplot(3, 2, i * 2 + 1)
    plt.title(f"Image {i}")
    plt.imshow(img, cmap="gray")
    plt.axis("off")

    plt.subplot(3, 2, i * 2 + 2)
    plt.title(f"Masque prédit {i}")
    plt.imshow(mask, cmap="gray")
    plt.axis("off")

plt.tight_layout()
plt.show()
