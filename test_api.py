"""Test script for the API endpoints."""
import requests
import json
import time

BASE_URL = "http://localhost:5000"

def test_retrieve_endpoint():
    """Test the /retrieve endpoint."""
    print("=" * 60)
    print("Testing /retrieve endpoint...")
    print("=" * 60)
    
    payload = {
        "claim_type": "Flood",
        "state": "Florida"
    }
    
    try:
        response = requests.post(f"{BASE_URL}/retrieve", json=payload)
        print(f"Status Code: {response.status_code}")
        print(f"Response:\n{json.dumps(response.json(), indent=2)}")
    except Exception as e:
        print(f"Error: {e}")

def test_query_endpoint():
    """Test the /query endpoint with Groq."""
    print("\n" + "=" * 60)
    print("Testing /query endpoint with Groq...")
    print("=" * 60)
    
    payload = {
        "question": "What are the coverage limits for flood insurance in Florida?",
        "case_context": {
            "claim_type": "Flood",
            "state": "Florida"
        }
    }
    
    try:
        response = requests.post(f"{BASE_URL}/query", json=payload)
        print(f"Status Code: {response.status_code}")
        print(f"Response:\n{json.dumps(response.json(), indent=2)}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    print("Waiting for API server to be ready...")
    time.sleep(2)
    
    test_retrieve_endpoint()
    test_query_endpoint()
