"""
Test script for the Query Understanding API
"""

import requests
import json

# API endpoint
BASE_URL = "http://localhost:8000"

def test_health():
    """Test health endpoint"""
    response = requests.get(f"{BASE_URL}/")
    print(f"Health check: {response.json()}")
    return response.status_code == 200

def test_prediction(query_text):
    """Test prediction endpoint"""
    url = f"{BASE_URL}/predict"
    payload = {"text": query_text}
    
    response = requests.post(url, json=payload)
    
    if response.status_code == 200:
        result = response.json()
        print(f"\n📝 Query: {query_text}")
        print(f"🎯 Intent: {result['intent']}")
        print(f"📚 Topic: {result['topic']}")
        print(f"📊 Difficulty: {result['difficulty_level']}")
        print(f"✨ Confidence: {result['confidence']:.2f}")
        if result['refined']:
            print("🔄 (Refined by LLM)")
        return result
    else:
        print(f"❌ Error: {response.status_code}")
        print(response.text)
        return None

def test_info():
    """Test info endpoint"""
    response = requests.get(f"{BASE_URL}/info")
    if response.status_code == 200:
        print("\n📋 Model Info:")
        print(json.dumps(response.json(), indent=2))
    return response.json()

if __name__ == "__main__":
    print("🧪 Testing Student Query Understanding API")
    print("=" * 40)
    
    # Test health
    if not test_health():
        print("❌ API not available. Make sure it's running with: uvicorn api.main:app --reload")
        exit(1)
    
    # Test info
    test_info()
    
    # Test predictions
    test_queries = [
        "I don't understand backpropagation",
        "Can you explain gradient descent?",
        "Give me an example of a neural network",
        "What's the difference between CNN and RNN?",
        "Show me a sample of transfer learning",
        "Quick review of optimization algorithms"
    ]
    
    print("\n🔮 Testing predictions...")
    for query in test_queries:
        test_prediction(query)
        print("-" * 40)