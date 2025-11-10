import asyncio
import os
from dotenv import load_dotenv
import requests
import json

# Load environment variables
load_dotenv()

def test_api_endpoints():
    """Test the RAG system API endpoints"""
    base_url = "http://localhost:8000"
    
    print("Testing RAG System API...")
    print("=" * 50)
    
    # Test 1: Root endpoint
    print("\n1. Testing root endpoint...")
    try:
        response = requests.get(f"{base_url}/")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {str(e)}")
        return False
    
    # Test 2: Health check
    print("\n2. Testing health check...")
    try:
        response = requests.get(f"{base_url}/health")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {str(e)}")
        return False
    
    # Test 3: Query the RAG system
    print("\n3. Testing RAG query...")
    test_questions = [
        "What is Retrieval-Augmented Generation?",
        "How does machine learning work?",
        "What is the purpose of vector databases?",
        "Explain deep learning in simple terms."
    ]
    
    for question in test_questions:
        print(f"\nQuestion: {question}")
        try:
            response = requests.post(
                f"{base_url}/query",
                json={"question": question, "k": 3}
            )
            print(f"Status: {response.status_code}")
            if response.status_code == 200:
                result = response.json()
                print(f"Answer: {result['answer']}")
                print(f"Sources: {len(result['source_documents'])} documents retrieved")
            else:
                print(f"Error: {response.text}")
        except Exception as e:
            print(f"Error: {str(e)}")
    
    return True

def check_environment():
    """Check if environment is properly set up"""
    print("Checking environment setup...")
    print("=" * 50)
    
    # Check if .env file exists
    if not os.path.exists(".env"):
        print("❌ .env file not found. Please copy .env.example to .env and add your OpenAI API key.")
        return False
    
    # Check if OpenAI API key is set
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your_openai_api_key_here":
        print("❌ OpenAI API key not set. Please add your API key to the .env file.")
        return False
    
    print("✅ Environment setup looks good!")
    return True

async def main():
    """Main test function"""
    print("RAG System Test Suite")
    print("=" * 50)
    
    # Check environment
    if not check_environment():
        print("\nPlease fix the environment issues before running the tests.")
        return
    
    # Check if server is running
    print("\nChecking if server is running...")
    try:
        response = requests.get("http://localhost:8000/", timeout=5)
        print("✅ Server is running!")
    except requests.exceptions.RequestException:
        print("❌ Server is not running. Please start the server with: python main.py")
        return
    
    # Run API tests
    if test_api_endpoints():
        print("\n" + "=" * 50)
        print("✅ All tests completed successfully!")
        print("\nYou can now:")
        print("1. Visit http://localhost:8000/docs for interactive API documentation")
        print("2. Use the /query endpoint to ask questions about the knowledge base")
        print("3. Modify knowledge_base.txt to add more information")
    else:
        print("\n❌ Some tests failed. Please check the error messages above.")

if __name__ == "__main__":
    asyncio.run(main())