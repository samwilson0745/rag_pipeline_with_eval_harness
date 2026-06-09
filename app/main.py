from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import time
from app.core.rewriter import rewrite_query
from app.core.retriever import hybrid_retrieve
from app.core.generator import generate_answer

app = FastAPI(title="RAG Pipeline", version="1.0")


from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app.mount("/static", StaticFiles(directory="app/static"), name="static")

@app.get("/")
def root():
    return FileResponse("app/static/index.html")

class QueryRequest(BaseModel):
    question: str
    use_hyde: bool = True

class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    chunks_used: int
    latency_ms: float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    start = time.time()
    
    # Step 1: rewrite query
    search_query = rewrite_query(request.question) if request.use_hyde else request.question
    
    # Step 2: hybrid retrieval
    chunks = hybrid_retrieve(search_query, top_n=5)
    
    # Step 3: generate answer
    result = generate_answer(request.question, chunks)
    
    latency_ms = (time.time() - start) * 1000
    
    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        chunks_used=result["chunks_used"],
        latency_ms=round(latency_ms, 2)
    )