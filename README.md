# RAG System with LangChain and FastAPI

A Retrieval-Augmented Generation (RAG) system built with LangChain and exposed via a Swagger (OpenAPI) interface using FastAPI in Python.

## Overview

This RAG pipeline allows the AI agent to first retrieve relevant information from a knowledge base and then use that context to generate accurate answers to your questions.

## Features

- **RAG Pipeline**: Combines retrieval and generation for accurate responses
- **FastAPI Integration**: RESTful API with automatic Swagger/OpenAPI documentation
- **Vector Store**: Uses FAISS for efficient similarity search
- **LangChain Integration**: Leverages LangChain for building the RAG chain
- **OpenAI Embeddings**: Uses OpenAI's embedding models for text representation

## Project Structure

```
rag-system/
├── main.py              # FastAPI application with RAG implementation
├── knowledge_base.txt   # Sample knowledge base (15 lines of text)
├── requirements.txt     # Python dependencies
├── .env.example        # Environment variables template
└── README.md           # This file
```

## Setup Instructions

### 1. Clone or Create the Project

If you're starting from scratch, create the project directory and files as shown above.

### 2. Install Dependencies

```bash
cd rag-system
pip install -r requirements.txt
```

### 3. Set Up Environment Variables

1. Copy the environment template:
```bash
cp .env.example .env
```

2. Edit the `.env` file and add your OpenAI API key:
```
OPENAI_API_KEY=your_actual_openai_api_key_here
```

To get an API key:
- Visit [OpenAI Platform](https://platform.openai.com/api-keys)
- Sign up or log in
- Create a new API key
- Copy the key to your `.env` file

### 4. Run the Application

```bash
python main.py
```

The server will start on `http://localhost:8000`

## API Documentation

Once the server is running, you can access:

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`
- **OpenAPI JSON**: `http://localhost:8000/openapi.json`

## API Endpoints

### 1. Root Endpoint
```
GET /
```
Returns a welcome message.

### 2. Health Check
```
GET /health
```
Returns the health status of the API and RAG system.

### 3. Query RAG System
```
POST /query
```
Query the RAG system with a question.

**Request Body:**
```json
{
    "question": "What is Retrieval-Augmented Generation?",
    "k": 3
}
```

**Response:**
```json
{
    "question": "What is Retrieval-Augmented Generation?",
    "answer": "Retrieval-Augmented Generation (RAG) combines retrieval systems with generative AI models...",
    "source_documents": [
        "Retrieval-Augmented Generation (RAG) combines retrieval systems with generative AI models.",
        "LangChain is a framework for building applications powered by language models.",
        "Vector databases store high-dimensional representations of text for efficient similarity search."
    ]
}
```

### 4. Reload Knowledge Base
```
POST /reload
```
Reloads the knowledge base and reinitializes the RAG system.

## Usage Examples

### Using curl

1. Check health:
```bash
curl http://localhost:8000/health
```

2. Query the system:
```bash
curl -X POST "http://localhost:8000/query" \
     -H "Content-Type: application/json" \
     -d '{"question": "What is machine learning?", "k": 2}'
```

### Using Python requests

```python
import requests

# Query the RAG system
response = requests.post(
    "http://localhost:8000/query",
    json={"question": "What is deep learning?", "k": 3}
)

result = response.json()
print(f"Question: {result['question']}")
print(f"Answer: {result['answer']}")
print(f"Sources: {result['source_documents']}")
```

## How It Works

1. **Document Loading**: The system loads text from `knowledge_base.txt`
2. **Text Splitting**: Documents are split into manageable chunks
3. **Embedding Generation**: Text chunks are converted to vector embeddings using OpenAI's models
4. **Vector Store**: Embeddings are stored in a FAISS vector database for efficient similarity search
5. **Query Processing**: When a question is received:
   - The question is embedded
   - Similar documents are retrieved from the vector store
   - The retrieved context and question are passed to an LLM
   - The LLM generates an answer based on the retrieved context

## Customization

### Adding More Knowledge

Simply add more text to `knowledge_base.txt` and reload the system using the `/reload` endpoint.

### Changing the LLM

Modify the `ChatOpenAI` initialization in `main.py`:
```python
llm = ChatOpenAI(model_name="gpt-4", temperature=0.1)
```

### Adjusting Retrieval Parameters

You can adjust the number of documents retrieved by changing the `k` parameter in your query request.

## Troubleshooting

### Common Issues

1. **API Key Error**: Make sure your OpenAI API key is correctly set in the `.env` file
2. **Import Errors**: Ensure all dependencies are installed correctly
3. **Memory Issues**: For large knowledge bases, consider using a more robust vector store

### Logs

The application prints logs to the console, including:
- RAG system initialization status
- Error messages
- Query processing information

## Dependencies

- FastAPI: Web framework for building APIs
- LangChain: Framework for building LLM applications
- OpenAI: For embeddings and language models
- FAISS: Vector similarity search
- Uvicorn: ASGI server

## Docker Deployment

### Using Docker Compose (Recommended)

1. Make sure you have Docker and Docker Compose installed

2. Set up your environment:
```bash
cp .env.example .env
# Edit .env with your OpenAI API key
```

3. Run with Docker Compose:
```bash
docker-compose up --build
```

The service will be available at `http://localhost:8000`

### Using Docker directly

1. Build the image:
```bash
docker build -t rag-system .
```

2. Run the container:
```bash
docker run -p 8000:8000 --env OPENAI_API_KEY=your_api_key_here rag-system
```

### Docker Benefits

- **Isolation**: Runs in a containerized environment
- **Portability**: Works on any system with Docker
- **Consistency**: Same environment everywhere
- **Health Checks**: Built-in health monitoring
- **Easy Deployment**: Simple one-command deployment

## Production Considerations

For production use, consider:

1. **Security**: Use proper API key management (e.g., Kubernetes secrets)
2. **Scaling**: Use load balancers for multiple instances
3. **Monitoring**: Add logging and monitoring solutions
4. **Rate Limiting**: Implement API rate limiting
5. **Persistence**: Use external vector stores for larger knowledge bases