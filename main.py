import os
import asyncio
from typing import List, Optional
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain.prompts import PromptTemplate

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="RAG System API",
    description="A Retrieval-Augmented Generation system built with LangChain and FastAPI",
    version="1.0.0"
)

# Pydantic models for request/response
class QueryRequest(BaseModel):
    question: str
    k: Optional[int] = 3  # Number of documents to retrieve

class QueryResponse(BaseModel):
    question: str
    answer: str
    source_documents: List[str]

# Global variables for RAG components
qa_chain = None
vector_store = None

async def initialize_rag_system():
    """Initialize the RAG system with knowledge base"""
    global qa_chain, vector_store
    
    # Check if OpenAI API key is set
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.startswith("sk-xxxxx"):
        print("Error: Invalid OpenAI API key. Please set a valid API key in the .env file.")
        print("You can get an API key from: https://platform.openai.com/api-keys")
        raise ValueError("Invalid OpenAI API key")
    """Initialize the RAG system with knowledge base"""
    global qa_chain, vector_store
    
    try:
        # Load the knowledge base
        loader = TextLoader("knowledge_base.txt")
        documents = loader.load()
        
        # Split documents into chunks
        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
        texts = text_splitter.split_documents(documents)
        
        # Create embeddings and vector store using OpenRouter
        embeddings = OpenAIEmbeddings(
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            openai_api_base="https://openrouter.ai/api/v1"
        )
        vector_store = FAISS.from_documents(texts, embeddings)
        
        # Create retriever
        retriever = vector_store.as_retriever(search_kwargs={"k": 3})
        
        # Create prompt template
        template = """Use the following pieces of context to answer the question at the end.
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        Keep the answer concise and relevant to the question.

        Context: {context}

        Question: {question}

        Helpful Answer:"""
        
        prompt = PromptTemplate(template=template, input_variables=["context", "question"])
        
        # Create the QA chain using OpenRouter
        llm = ChatOpenAI(
            model_name="openai/gpt-3.5-turbo",
            temperature=0,
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            openai_api_base="https://openrouter.ai/api/v1"
        )
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True
        )
        
        print("RAG system initialized successfully!")
        
    except Exception as e:
        print(f"Error initializing RAG system: {str(e)}")
        raise

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage the lifecycle of the RAG system"""
    # Startup
    await initialize_rag_system()
    yield
    # Shutdown (if needed)
    print("Shutting down RAG system...")

app = FastAPI(
    title="RAG System API",
    description="A Retrieval-Augmented Generation system built with LangChain and FastAPI",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "RAG System API is running!"}

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "rag_initialized": qa_chain is not None}

@app.post("/query", response_model=QueryResponse)
async def query_rag_system(request: QueryRequest):
    """
    Query the RAG system with a question
    
    - **question**: The question to ask the RAG system
    - **k**: Number of source documents to retrieve (optional, default: 3)
    """
    if qa_chain is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    try:
        # Update retriever k value if provided
        if request.k != 3:
            retriever = vector_store.as_retriever(search_kwargs={"k": request.k})
            qa_chain.retriever = retriever
        
        # Query the RAG system
        result = qa_chain.invoke({"query": request.question})
        
        # Extract source documents
        source_docs = [doc.page_content for doc in result.get("source_documents", [])]
        
        return QueryResponse(
            question=request.question,
            answer=result["result"],
            source_documents=source_docs
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

@app.post("/reload")
async def reload_knowledge_base():
    """Reload the knowledge base and reinitialize the RAG system"""
    try:
        await initialize_rag_system()
        return {"message": "Knowledge base reloaded successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reloading knowledge base: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)