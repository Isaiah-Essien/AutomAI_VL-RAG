from openai import OpenAI
import os

# Use Vercel AI Gateway endpoint
api_key = os.getenv("AI_GATEWAY_API_KEY")
client = OpenAI(
    api_key=api_key,
    base_url='https://ai-gateway.vercel.sh/v1'  # Vercel AI Gateway endpoint
)

print("Checking available models via Vercel AI Gateway...")
print("This may include models from multiple providers...")

try:
    # List models available through the gateway
    models = client.models.list()

    print(f"\nTotal models available: {len(models.data)}")
    print("\nAvailable models through gateway:")

    # Categorize models by provider
    model_categories = {
        'OpenAI': [],
        'Anthropic': [],
        'Google': [],
        'Other': []
    }

    for model in models.data:
        model_id = model.id

        # Categorize based on naming pattern
        if model_id.startswith('openai/'):
            model_categories['OpenAI'].append(model_id.replace('openai/', ''))
        elif model_id.startswith('anthropic/'):
            model_categories['Anthropic'].append(
                model_id.replace('anthropic/', ''))
        elif model_id.startswith('google/'):
            model_categories['Google'].append(model_id.replace('google/', ''))
        else:
            model_categories['Other'].append(model_id)

    # Display categorized models
    for category, models_list in model_categories.items():
        if models_list:
            print(f"\n{category}:")
            for model in sorted(models_list):
                print(f"  - {model}")

    # Recommended models for this task
    print("\n" + "="*60)
    print("RECOMMENDED MODELS FOR CLINICAL TEXT ANALYSIS:")
    print("="*60)

    recommendations = [
        ("openai/gpt-4o-mini", "Cost-effective, good quality, fast"),
        ("openai/gpt-4o", "Higher quality, good balance of cost/performance"),
        ("anthropic/claude-3-5-sonnet", "Excellent for narrative/clinical reasoning"),
        ("openai/gpt-3.5-turbo", "Fastest, most economical for simpler tasks"),
        ("google/gemini-1.5-pro", "Strong reasoning capabilities")
    ]

    for i, (model_name, description) in enumerate(recommendations, 1):
        available = any(model_name in model.id for model in models.data)
        status = "✓ Available" if available else "✗ Not available"
        print(f"{i}. {model_name:<30} {description:<50} {status}")

    # Usage example
    print("\n" + "="*60)
    print("USAGE EXAMPLE:")
    print("="*60)
    print("To use any of these models in your code:")
    print('''
response = client.chat.completions.create(
    model="openai/gpt-4o-mini",  # or any model from above
    messages=[
        {"role": "user", "content": "Your prompt here"}
    ]
)''')

    # Check connectivity with a test call
    print("\n" + "="*60)
    print("CONNECTIVITY TEST:")
    print("="*60)

    try:
        test_response = client.chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=[
                {"role": "user", "content": "Say 'Connection successful'"}],
            max_tokens=10
        )
        print(f" Connection test successful")
        print(f"  Response: {test_response.choices[0].message.content}")
        print(f"  Model used: openai/gpt-4o-mini")
    except Exception as test_error:
        print(f" Connection test failed: {test_error}")
        print("  Check your API key and network connectivity")

except Exception as e:
    print(f"Error accessing models: {e}")
    print("\nTroubleshooting:")
    print("1. Verify AI_GATEWAY_API_KEY is set correctly")
    print("2. Check if you have access to Vercel AI Gateway")
    print("3. Verify network connectivity")
    print("4. Try a direct test:")
    print('''
import requests
response = requests.get(
    "https://ai-gateway.vercel.sh/v1/models",
    headers={"Authorization": f"Bearer {api_key}"}
)
print(response.status_code, response.text)''')
