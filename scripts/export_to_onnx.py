"""Export the trained PyTorch model checkpoint to ONNX.

Usage:
    python scripts/export_to_onnx.py --input best_product_classifier.pth --output best_product_classifier.onnx

This script requires PyTorch to be installed locally.
"""
import argparse
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to input PyTorch .pth or .pkl file")
    parser.add_argument("--output", required=True, help="Path to output ONNX file")
+    parser.add_argument("--opset", type=int, default=11)
    args = parser.parse_args()

    try:
        import torch
        import torch.nn as nn
        from torchvision import models
    except ModuleNotFoundError:
        print("PyTorch not installed. Install it to run this script.")
        return

    if not os.path.exists(args.input):
        print(f"Input file not found: {args.input}")
        return

    # create model architecture matching training
    model = models.mobilenet_v3_large(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 10)

    state = torch.load(args.input, map_location='cpu')
    try:
        model.load_state_dict(state)
    except Exception:
        # maybe the checkpoint contains a 'state_dict' key
        model.load_state_dict(state.get('state_dict', state))

    model.eval()

    dummy = torch.randn(1, 3, 224, 224)
    print(f"Exporting to {args.output} (opset {args.opset})...")
    torch.onnx.export(model, dummy, args.output, input_names=["input"], output_names=["output"], opset_version=args.opset)
    print("Export complete.")


if __name__ == '__main__':
    main()
