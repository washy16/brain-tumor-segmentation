import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

# -----------------------------
# CONFIGURATION
# -----------------------------
IMAGE_DIR = "data/images"
MASK_DIR = "data/masks"
IMG_SIZE = 256
BATCH_SIZE = 8
EPOCHS = 10
MODEL_SAVE_PATH = "model/unet_model.keras"  # format natif Keras

# -----------------------------
# FONCTION POUR CHARGER LES DONNEES
# -----------------------------
def load_data(image_dir, mask_dir, img_size):
    image_files = sorted(os.listdir(image_dir))
    mask_files = sorted(os.listdir(mask_dir))

    images = []
    masks = []

    for img_file, mask_file in zip(image_files, mask_files):
        img = Image.open(os.path.join(image_dir, img_file)).convert("L")
        img = img.resize((img_size, img_size))
        img = np.array(img) / 255.0
        images.append(img)

        mask = Image.open(os.path.join(mask_dir, mask_file)).convert("L")
        mask = mask.resize((img_size, img_size))
        mask = np.array(mask) / 255.0
        masks.append(mask)

    images = np.expand_dims(np.array(images), axis=-1)  # (N, H, W, 1)
    masks = np.expand_dims(np.array(masks), axis=-1)    # (N, H, W, 1)

    return images, masks

# -----------------------------
# U-NET SIMPLE
# -----------------------------
def build_unet(input_size=(IMG_SIZE, IMG_SIZE, 1)):
    inputs = layers.Input(input_size)

    # Encoder
    c1 = layers.Conv2D(16, 3, activation='relu', padding='same')(inputs)
    c1 = layers.Conv2D(16, 3, activation='relu', padding='same')(c1)
    p1 = layers.MaxPooling2D(2)(c1)

    c2 = layers.Conv2D(32, 3, activation='relu', padding='same')(p1)
    c2 = layers.Conv2D(32, 3, activation='relu', padding='same')(c2)
    p2 = layers.MaxPooling2D(2)(c2)

    c3 = layers.Conv2D(64, 3, activation='relu', padding='same')(p2)
    c3 = layers.Conv2D(64, 3, activation='relu', padding='same')(c3)
    p3 = layers.MaxPooling2D(2)(c3)

    # Bottleneck
    c4 = layers.Conv2D(128, 3, activation='relu', padding='same')(p3)
    c4 = layers.Conv2D(128, 3, activation='relu', padding='same')(c4)

    # Decoder
    u5 = layers.UpSampling2D(2)(c4)
    u5 = layers.Concatenate()([u5, c3])
    c5 = layers.Conv2D(64, 3, activation='relu', padding='same')(u5)
    c5 = layers.Conv2D(64, 3, activation='relu', padding='same')(c5)

    u6 = layers.UpSampling2D(2)(c5)
    u6 = layers.Concatenate()([u6, c2])
    c6 = layers.Conv2D(32, 3, activation='relu', padding='same')(u6)
    c6 = layers.Conv2D(32, 3, activation='relu', padding='same')(c6)

    u7 = layers.UpSampling2D(2)(c6)
    u7 = layers.Concatenate()([u7, c1])
    c7 = layers.Conv2D(16, 3, activation='relu', padding='same')(u7)
    c7 = layers.Conv2D(16, 3, activation='relu', padding='same')(c7)

    outputs = layers.Conv2D(1, 1, activation='sigmoid')(c7)

    model = models.Model(inputs, outputs)
    return model

# -----------------------------
# CHARGEMENT DES DONNEES
# -----------------------------
print("Chargement des images et masques...")
X, Y = load_data(IMAGE_DIR, MASK_DIR, IMG_SIZE)
print(f"Images: {X.shape}, Masques: {Y.shape}")

# Split train/validation
X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.2, random_state=42)

# -----------------------------
# ENTRAÎNEMENT
# -----------------------------
model = build_unet()
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

print("Début de l'entraînement...")
history = model.fit(
    X_train, Y_train,
    validation_data=(X_val, Y_val),
    batch_size=BATCH_SIZE,
    epochs=EPOCHS
)

# -----------------------------
# SAUVEGARDE DU MODELE
# -----------------------------
os.makedirs("model", exist_ok=True)
model.save(MODEL_SAVE_PATH)  # ici format natif Keras (.keras)
print(f"✅ Modèle sauvegardé : {MODEL_SAVE_PATH}")

