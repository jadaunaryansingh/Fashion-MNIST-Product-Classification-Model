"""Simple test client for the API.

Usage:
    python scripts/test_api.py --url http://localhost:8000 --image test.jpg

Requires: requests
"""
import argparse
import requests
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', required=True, help='Base URL for the API (e.g. http://localhost:8000)')
    parser.add_argument('--image', required=False, help='Path to image to POST to /api/predict')
    args = parser.parse_args()

    base = args.url.rstrip('/')

    try:
        r = requests.get(f'{base}/health', timeout=10)
        print('GET /health ->', r.status_code, r.text)
    except Exception as e:
        print('Health check failed:', e)

    try:
        r = requests.get(f'{base}/api/samples', timeout=10)
        print('GET /api/samples ->', r.status_code)
        if r.ok:
            print('Samples count:', len(r.json()))
    except Exception as e:
        print('Samples request failed:', e)

    if args.image:
        try:
            with open(args.image, 'rb') as f:
                files = {'file': (args.image, f, 'image/jpeg')}
                r = requests.post(f'{base}/api/predict', files=files, timeout=30)
                print('POST /api/predict ->', r.status_code)
                try:
                    print(r.json())
                except Exception:
                    print(r.text)
        except FileNotFoundError:
            print('Image file not found:', args.image)


if __name__ == '__main__':
    main()
