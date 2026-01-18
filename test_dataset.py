import matplotlib.pyplot as plt
from PIL import Image

img = Image.open("data/images/img_0.png")
mask = Image.open("data/masks/mask_0.png")

plt.figure(figsize=(8,4))
plt.subplot(1,2,1)
plt.title("Image IRM")
plt.imshow(img, cmap="gray")
plt.axis("off")

plt.subplot(1,2,2)
plt.title("Masque")
plt.imshow(mask, cmap="gray")
plt.axis("off")

plt.show()
