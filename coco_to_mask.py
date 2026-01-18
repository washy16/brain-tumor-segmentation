import numpy as np
import cv2
import matplotlib.pyplot as plt
from datasets import load_dataset

dataset = load_dataset("dwb2023/brain-tumor-image-dataset-semantic-segmentation")

sample = dataset["train"][0]

# Image
image = np.array(sample["image"])
h, w = sample["height"], sample["width"]

# Masque vide
mask = np.zeros((h, w), dtype=np.uint8)

# Segmentation COCO → masque
for seg in sample["segmentation"]:
    pts = np.array(seg).reshape(-1, 2).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255)

# Affichage
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.title("Image IRM")
plt.imshow(image, cmap="gray")
plt.axis("off")

plt.subplot(1,2,2)
plt.title("Masque")
plt.imshow(mask, cmap="gray")
plt.axis("off")

plt.show()
