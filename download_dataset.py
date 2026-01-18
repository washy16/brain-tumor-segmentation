from datasets import load_dataset

# Remplace "dwb2023/brain-tumor-image-dataset-semantic-segmentation"
# par l’identifiant du dataset Hugging Face
dataset = load_dataset("dwb2023/brain-tumor-image-dataset-semantic-segmentation")

print(dataset)
