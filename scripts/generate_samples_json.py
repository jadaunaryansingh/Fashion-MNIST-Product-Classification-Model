import io
import os
import json
import base64
import random
import numpy as np
import pandas as pd
from PIL import Image

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
csv_path = os.path.join(base_dir, "Data", "fashion-mnist_test.csv")
out_path = os.path.join(base_dir, "samples.json")

print(f"Reading CSV from {csv_path}...")
df = pd.read_csv(csv_path)

samples = []
# Select 5 samples per class (50 total)
for label_idx, class_name in enumerate(class_names):
    class_df = df[df.iloc[:, 0] == label_idx]
    sampled_rows = class_df.sample(n=min(5, len(class_df)), random_state=42)
    
    for idx, row in sampled_rows.iterrows():
        pixels = row.iloc[1:].values.astype(np.uint8).reshape(28, 28)
        pil_img = Image.fromarray(pixels).convert('L')
        
        buffered = io.BytesIO()
        pil_img.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        samples.append({
            "id": int(idx),
            "true_label": class_name,
            "image": f"data:image/png;base64,{img_str}"
        })

print(f"Saving {len(samples)} samples to {out_path}...")
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(samples, f, indent=2)

print("Done! File size:", os.path.getsize(out_path), "bytes")
