"""Download a sample image from /api/samples and POST it to /api/predict

Usage:
    python scripts/fetch_and_predict.py --url https://fashion-mnist-product-classification.onrender.com
"""
import argparse
import base64
import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', required=True, help='Base URL for the API')
    args = parser.parse_args()

    base = args.url.rstrip('/')

    r = requests.get(f'{base}/api/samples', timeout=10)
    r.raise_for_status()
    samples = r.json()
    if not samples:
        print('No samples returned')
        return

    img_data = samples[0]['image']
    if ',' in img_data:
        img_data = img_data.split(',', 1)[1]
    img_bytes = base64.b64decode(img_data)

    fname = 'sample.png'
    with open(fname, 'wb') as f:
        f.write(img_bytes)
    print(f'Saved sample image to {fname}')

    files = {'file': (fname, open(fname, 'rb'), 'image/png')}
    r = requests.post(f'{base}/api/predict', files=files, timeout=30)
    print('POST /api/predict ->', r.status_code)
    try:
        print(r.json())
    except Exception:
        print(r.text)


if __name__ == '__main__':
    main()
