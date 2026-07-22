import io
import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps
import numpy as np

# Lazy-load heavy ML libs (torch, torchvision) inside `load_model` so
# the module can import successfully in environments where torch isn't
# installed (e.g. some serverless platforms). If torch isn't present
# we keep `classifier_model` as None and return 503 from inference.
TORCH_AVAILABLE = False
classifier_model = None
preprocess = None
device = None
ONNX_AVAILABLE = False
onnx_session = None

app = FastAPI(title="Fashion Product Classifier API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get('/favicon.ico')
async def favicon():
    # Serve frontend favicon if present, otherwise return no-content so browsers stop requesting.
    ico_path = os.path.join('frontend', 'public', 'favicon.ico')
    png_path = os.path.join('frontend', 'public', 'favicon.png')
    if os.path.exists(ico_path):
        return FileResponse(ico_path)
    if os.path.exists(png_path):
        return FileResponse(png_path)
    return Response(status_code=204)

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

macro_mapping = {
    "T-shirt/top": "Tops & Outerwear",
    "Pullover": "Tops & Outerwear",
    "Dress": "Tops & Outerwear",
    "Coat": "Tops & Outerwear",
    "Shirt": "Tops & Outerwear",
    "Trouser": "Trousers & Bottoms",
    "Sandal": "Footwear",
    "Sneaker": "Footwear",
    "Ankle boot": "Footwear",
    "Bag": "Accessories & Bags"
}

def load_model():
    global TORCH_AVAILABLE, classifier_model, preprocess, device
    try:
        import torch
        import torch.nn as nn
        from torchvision import models, transforms
        TORCH_AVAILABLE = True
    except ModuleNotFoundError as e:
        print(f"PyTorch not available: {e}")
        TORCH_AVAILABLE = False
        # Try to load an ONNX model as a fallback when torch isn't installed.
        try:
            import onnxruntime as ort
            global ONNX_AVAILABLE, onnx_session
            onnx_path = "best_product_classifier.onnx"

            # If ONNX not present locally, try downloading from ONNX_MODEL_URL env var
            if not os.path.exists(onnx_path):
                onnx_url = os.environ.get('ONNX_MODEL_URL')
                if onnx_url:
                    # Download with retries and exponential backoff
                    import time
                    try:
                        import requests
                        print(f"Attempting to download ONNX model from {onnx_url}...")
                        max_attempts = 5
                        backoff = 2
                        for attempt in range(1, max_attempts + 1):
                            try:
                                r = requests.get(onnx_url, timeout=30)
                                r.raise_for_status()
                                with open(onnx_path, 'wb') as f:
                                    f.write(r.content)
                                print(f"Saved ONNX model to {onnx_path}")
                                break
                            except Exception as de:
                                print(f"Attempt {attempt} failed: {de}")
                                if attempt == max_attempts:
                                    print("Exceeded max download attempts; giving up.")
                                else:
                                    sleep_time = backoff ** attempt
                                    print(f"Retrying in {sleep_time}s...")
                                    time.sleep(sleep_time)
                    except Exception as de:
                        print(f"Failed to download ONNX model from {onnx_url}: {de}")

            if os.path.exists(onnx_path):
                try:
                    onnx_session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
                    ONNX_AVAILABLE = True
                    print(f"Loaded ONNX model from {onnx_path}")
                    return 'onnx'
                except Exception as loe:
                    print(f"Failed to create ONNX InferenceSession: {loe}")
            else:
                print("ONNX model file not found.")
        except Exception as oe:
            print(f"ONNXRuntime not available or failed to load: {oe}")
        return None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"FastAPI using device: {device}")

    model = models.mobilenet_v3_large(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 10)

    model_path = "best_product_classifier.pkl"
    if not os.path.exists(model_path):
        model_path = "best_product_classifier.pth"

    if not os.path.exists(model_path):
        raise FileNotFoundError("Model weight file not found. Please train the model first.")

    print(f"Loading weights from {model_path}...")
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # store preprocess so inference can use it
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    classifier_model = model
    return model


# Attempt to load model, but don't let a missing torch break module import.
try:
    _ = load_model()
except Exception as e:
    print(f"Error loading model: {e}")
    classifier_model = None

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if (not TORCH_AVAILABLE or classifier_model is None) and not ONNX_AVAILABLE:
        raise HTTPException(status_code=503, detail="Classifier model/runtime not available on this server. Consider deploying with PyTorch, or convert the model to ONNX and use onnxruntime.")
        
    try:
        contents = await file.read()
        raw_image = Image.open(io.BytesIO(contents))
        
        gray_image = raw_image.convert('L')
        np_img = np.array(gray_image)
        
        h, w = np_img.shape
        border_pixels = np.concatenate([
            np_img[0, :],
            np_img[:, 0],
            np_img[:, -1]
        ])
        avg_border = np.median(border_pixels)
        
        np_img = np.abs(np_img.astype(np.float32) - avg_border).astype(np.uint8)
        
        gray_diff = Image.fromarray(np_img)
        max_dim = max(w, h)
        squared_image = Image.new('L', (max_dim, max_dim), 0)
        if w > h:
            squared_image.paste(gray_diff, (0, (max_dim - h) // 2))
        else:
            squared_image.paste(gray_diff, ((max_dim - w) // 2, 0))
            
        np_img = np.array(squared_image)
        
        margin = int(max_dim * 0.05)
        margin_bottom = int(max_dim * 0.05)
        np_img[:margin, :] = 0
        np_img[-margin_bottom:, :] = 0
        np_img[:, :margin] = 0
        np_img[:, -margin:] = 0
        
        np_img[np_img < 15] = 0
        
        min_val = np_img.min()
        max_val = np_img.max()
        if max_val > min_val:
            np_img = ((np_img - min_val) / (max_val - min_val) * 255).astype(np.uint8)
            
        image = Image.fromarray(np_img).convert('RGB')
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")
        
    try:
        image_mirrored = ImageOps.mirror(image)

        if TORCH_AVAILABLE and classifier_model is not None:
            import torch

            input_tensor = preprocess(image).unsqueeze(0).to(device)
            input_tensor_mirrored = preprocess(image_mirrored).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = classifier_model(input_tensor)
                outputs_mirrored = classifier_model(input_tensor_mirrored)

                probs = torch.softmax(outputs, dim=1)[0]
                probs_mirrored = torch.softmax(outputs_mirrored, dim=1)[0]

        elif ONNX_AVAILABLE and onnx_session is not None:
            def to_onnx_input(pil_img):
                arr = pil_img.resize((224, 224)).convert('RGB')
                arr = np.asarray(arr, dtype=np.float32) / 255.0
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                arr = (arr - mean) / std
                arr = arr.transpose(2, 0, 1)
                return arr[np.newaxis, :]

            input_np = to_onnx_input(image)
            input_np_m = to_onnx_input(image_mirrored)

            input_name = onnx_session.get_inputs()[0].name
            out = onnx_session.run(None, {input_name: input_np})[0]
            out_m = onnx_session.run(None, {input_name: input_np_m})[0]

            def softmax_np(x):
                e = np.exp(x - np.max(x, axis=1, keepdims=True))
                return e / e.sum(axis=1, keepdims=True)

            probs = softmax_np(out)[0]
            probs_mirrored = softmax_np(out_m)[0]

        else:
            raise HTTPException(status_code=503, detail="No available runtime for inference.")

        probabilities = (probs + probs_mirrored) / 2.0

        if isinstance(probabilities, np.ndarray):
            pred_class_idx = int(np.argmax(probabilities))
            confidence = float(probabilities[pred_class_idx])
            scores = {class_names[i]: float(probabilities[i]) for i in range(len(class_names))}
        else:
            import torch as _torch
            confidence, pred_class_idx_tensor = _torch.max(probabilities, dim=0)
            pred_class_idx = int(pred_class_idx_tensor.item())
            confidence = float(confidence.item())
            scores = {class_names[i]: float(probabilities[i].item()) for i in range(len(class_names))}
        
        macro_scores = {}
        for fine_class, score in scores.items():
            macro_class = macro_mapping[fine_class]
            macro_scores[macro_class] = macro_scores.get(macro_class, 0.0) + score
            
        best_macro_class = max(macro_scores, key=macro_scores.get)
        best_macro_confidence = macro_scores[best_macro_class]
        
        sorted_macro_scores = sorted(macro_scores.items(), key=lambda x: x[1], reverse=True)
        sorted_fine_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        return {
            "predicted_macro": best_macro_class,
            "macro_confidence": best_macro_confidence,
            "predicted_fine": class_names[pred_class_idx],
            "fine_confidence": confidence,
            "macro_probabilities": dict(sorted_macro_scores),
            "fine_probabilities": dict(sorted_fine_scores)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


@app.get('/health')
def health():
    """Simple health endpoint to verify what runtime is available."""
    runtime = 'none'
    if TORCH_AVAILABLE:
        runtime = 'torch'
    elif ONNX_AVAILABLE:
        runtime = 'onnx'

    return {
        'status': 'ok',
        'runtime': runtime,
        'torch_available': TORCH_AVAILABLE,
        'onnx_available': ONNX_AVAILABLE
    }

@app.get("/api/samples")
def get_samples():
    try:
        import pandas as pd
        import random
        import base64
        import numpy as np
        
        test_df = pd.read_csv("Data/fashion-mnist_test.csv")
        samples = []
        indices = random.sample(range(len(test_df)), 5)
        for idx in indices:
            row = test_df.iloc[idx]
            label = int(row.iloc[0])
            pixels = row.iloc[1:].values.astype(np.uint8).reshape(28, 28)
            
            pil_img = Image.fromarray(pixels).convert('L')
            buffered = io.BytesIO()
            pil_img.save(buffered, format="PNG")
            img_str = base64.b64encode(buffered.getvalue()).decode()
            
            samples.append({
                "id": int(idx),
                "true_label": class_names[label],
                "image": f"data:image/png;base64,{img_str}"
            })
        return samples
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch samples: {str(e)}")

frontend_build_path = "frontend/dist"
if os.path.exists(frontend_build_path):
    app.mount("/", StaticFiles(directory=frontend_build_path, html=True), name="static")
else:
    print(f"Warning: '{frontend_build_path}' directory not found yet. Build the React app first.")
