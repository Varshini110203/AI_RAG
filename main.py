import requests
import warnings
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

warnings.filterwarnings('ignore')

def test_grok_api():
    api_url = os.getenv("API_URL")
    api_key = os.getenv("API_KEY")
    
    if not api_url or not api_key:
        print("❌ Missing API_URL or API_KEY in .env file")
        return
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "messages": [
            {"role": "user", "content": "Hello, are you working?"}
        ],
        "model": "llama-3.1-8b-instant"
    }
    
    try:
        response = requests.post(api_url, headers=headers, json=payload, timeout=30, verify=False)
        
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            print("✅ API call successful!")
            result = response.json()
            print(f"Response: {result['choices'][0]['message']['content']}")
        else:
            print(f"❌ API call failed with status: {response.status_code}")
            print(f"Error: {response.text}")
            
    except requests.exceptions.RequestException as e:
        print(f"❌ Request failed: {e}")

# Run the test
test_grok_api()
