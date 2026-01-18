from datasets import load_dataset

dataset = load_dataset("dwb2023/brain-tumor-image-dataset-semantic-segmentation")

print(dataset)
print(dataset["train"].column_names)
