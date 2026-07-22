import os
import torch
import torch.nn as nn
from torchvision import models

def convert():
    model_path = "best_product_classifier.pth"
    if not os.path.exists(model_path):
        model_path = "best_product_classifier.pkl"
    
    if not os.path.exists(model_path):
        print(f"Error: Neither best_product_classifier.pth nor .pkl found!")
        return

    print(f"Loading PyTorch model from {model_path}...")
    model = models.mobilenet_v3_large(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 10)

    state_dict = torch.load(model_path, map_location='cpu')
    model.load_state_dict(state_dict)
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224)
    onnx_path = "best_product_classifier.onnx"

    print(f"Exporting ONNX model to {onnx_path}...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    print(f"ONNX model saved successfully to {onnx_path} ({os.path.getsize(onnx_path)} bytes)!")

if __name__ == "__main__":
    convert()
