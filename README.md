# PathMNIST Interpretability

A project exploring interpretability methods for PathMNIST classification.

## Overview

This project implements visualization techniques to understand how deep learning models make predictions on the PathMNIST dataset. PathMNIST is a medical imaging dataset containing 9 classes of histopathology images. We compare two interpretability approaches: GradCAM for CNN-based models (ResNet18) and self-attention visualization for Vision Transformer (ViT) models. These methods help identify which image regions the models focus on when making classification decisions, which is crucial for building trust in medical AI applications.

## Contents

- `notebooks/gradcam_resnet18.ipynb` - GradCAM visualization for ResNet18
- `notebooks/vit_self_attention_visualization.ipynb` - Vision Transformer self-attention visualization
- `result/` - Generated visualization results

## Limitations

The GradCAM implementation for ResNet18 has some limitations. The visualizations have coarse resolution and sensitivity due to the network's downsampling, which can miss fine-grained details and limit reliable medical interpretation. It only highlights positive contributions and focuses on a single layer (layer4), potentially overlooking important features in earlier layers. The heatmaps may also be noisy or highlight regions that aren't directly relevant to the prediction. Hence, the comparision with attention-based explanations in transformer (ViT) models.

## Requirements

Install the required packages using pip:

```bash
pip install medmnist torch torchvision transformers datasets
```

Key dependencies:

- `medmnist` - Medical MNIST dataset collection including PathMNIST
- `torch` & `torchvision` - PyTorch framework and vision utilities
- `transformers` - Hugging Face transformers library for ViT models
- `datasets` - Dataset utilities

## Usage

1. Open either notebook in Jupyter or Google Colab
2. Run all cells sequentially to:
   - Download and preprocess the PathMNIST dataset
   - Train the respective model (ResNet18 or ViT)
   - Generate interpretability visualizations
3. The visualizations will be displayed inline and can be saved to the `result/` directory

Note: The notebooks include model training, so expect several minutes of runtime depending on your hardware. GPU acceleration is recommended for faster training.
