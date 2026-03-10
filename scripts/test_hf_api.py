import requests
import os
from dotenv import load_dotenv

load_dotenv()

HF_API_KEY = os.getenv("HF_API_KEY")

print(f"API Key exists: {bool(HF_API_KEY)}")
print(f"API Key starts with: {HF_API_KEY[:10] if HF_API_KEY else 'None'}...")

# Test different API URLs
API_URLS = [
    "https://router.huggingface.co/novita/meta-llama/Llama-3.2-3B-Instruct",
    "https://router.huggingface.co/together/meta-llama/Llama-3.2-3B-Instruct",
    "https://router.huggingface.co/fireworks-ai/meta-llama/Llama-3.2-3B-Instruct",
]

headers = {
    "Authorization": f"Bearer {HF_API_KEY}"
}

payload = {
    "inputs": "Hello, how are you?",
    "parameters": {
        "max_new_tokens": 50
    }
}

for url in API_URLS:
    print(f"\nCalling API: {url}")
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.text[:300] if response.text else 'Empty'}")
    except Exception as e:
        print(f"Error: {e}")
