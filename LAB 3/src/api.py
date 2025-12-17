import sys
import os

# Add parent directory to path to allow 'src' package imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from src.rag_engine import RAGEngine
import uvicorn

app = FastAPI(
    title="EMSI Chatbot API",
    description="RAG-based chatbot API for EMSI (École Marocaine des Sciences de l'Ingénieur)",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware for Flutter/Web/Mobile app access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
rag_engine = RAGEngine()

class QueryRequest(BaseModel):
    query: str
    temperature: float = 0.3
    top_p: float = 0.85
    top_k: int = 40

class QueryResponse(BaseModel):
    response: str

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/chat", response_model=QueryResponse)
def chat(request: QueryRequest):
    try:
        response = rag_engine.query(
            request.query,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k
        )
        return QueryResponse(response=response)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def start_api():
    uvicorn.run(app, host="0.0.0.0", port=3000)

if __name__ == "__main__":
    start_api()
