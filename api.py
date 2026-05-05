"""
FastAPI Application - Exposes RAG system as REST API
Provides endpoints for querying and system management
"""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
from query_processor import QueryProcessor
from rag_system import RAGConfig

# Global processor instance
processor = None


class QueryRequest(BaseModel):
    """Request model for query endpoint"""
    question: str


class QueryResponse(BaseModel):
    """Response model for query endpoint"""
    query: str
    answer: str
    processing_type: str
    confidence: str
    context_used: bool



@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events"""
    global processor
    
    # Startup
    print("Initializing RAG System for FastAPI...")
    try:
        processor = QueryProcessor()
        print("✓ RAG System initialized successfully!")
    except Exception as e:
        print(f"✗ Error initializing system: {e}")
        raise
    
    yield
    
    # Shutdown
    print("Shutting down FastAPI application...")


app = FastAPI(
    title="RAG Query API",
    description="REST API for RAG-based Query Answering System",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/", tags=["Info"])
async def root():
    """Root endpoint with API information"""
    return {
        "name": "RAG Query API",
        "description": "REST API for RAG-based Query Answering System",
        "status": "running"
    }


@app.post("/api/query", response_model=QueryResponse, tags=["Query"])
async def process_query(request: QueryRequest):
    """
    Process a query using the RAG system
    
    The system will:
    - Analyze if the query is domain-specific
    - Use RAG (document retrieval) if applicable
    - Fall back to generic LLM if needed
    """
    if processor is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    try:
        result = processor.process_query_with_details(request.question)
        
        return QueryResponse(
            query=result["query"],
            answer=result["answer"],
            processing_type=result["processing_type"],
            confidence=result["confidence"],
            context_used=result["context_used"]
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")



if __name__ == "__main__":
    import uvicorn
    
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")
    
    print(f"\n{'='*70}")
    print("Starting RAG Query API Server")
    print(f"{'='*70}")
    print(f"Server running at http://{host}:{port}")
    print(f"API Documentation at http://{host}:{port}/docs")
    print(f"{'='*70}\n")
    
    uvicorn.run(app, host=host, port=port)
