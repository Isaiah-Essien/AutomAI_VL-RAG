# check_models.py
from openai import OpenAI
import os

api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

print("Checking available OpenAI models...")
models = client.models.list()

print(f"\nTotal models available: {len(models.data)}")
print("\nAvailable GPT models:")

for model in models.data:
    model_id = model.id
    if 'gpt' in model_id:
        print(f"  - {model_id}")

print("\nRecommended models for your task:")
print("  1. gpt-4o-mini (cheapest, good quality)")
print("  2. gpt-3.5-turbo (fast, inexpensive)")
print("  3. gpt-4o (higher quality)")
