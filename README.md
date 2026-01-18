# Brain Tumor Segmentation with U-Net

This project performs **semantic segmentation** of brain tumors on MRI images using a **U-Net** architecture in TensorFlow/Keras.

## Dataset

Dataset used: [Hugging Face Brain Tumor Image Dataset](https://huggingface.co/datasets/dwb2023/brain-tumor-image-dataset-semantic-segmentation)  

Structure after preprocessing:

## Scripts

- `train.py` : Train the U-Net model  
- `predict.py` : Predict mask for a single image  
- `predict_batch.py` : Predict masks for all images in `data/images/`

## Model

- Saved in `model/unet_model.keras`  
- Can be loaded using TensorFlow/Keras `load_model()`

## Usage

1. Train the model:
```bash
python train.py
