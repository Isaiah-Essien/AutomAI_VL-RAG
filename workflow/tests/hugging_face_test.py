import requests
import os

api_key = os.getenv('HUGGINGFACE_API_KEY')
headers = {"Authorization": f"Bearer {api_key}"}

# Test PMC LLAMA
response = requests.post(
    "https://bqxk5bq2tp7w1awi.us-east-1.aws.endpoints.huggingface.cloud",
    headers=headers,
    json={"inputs": "What is breat cancer"}
)
print(f"PMC LLAMA: {response.status_code} - {response.text}")


