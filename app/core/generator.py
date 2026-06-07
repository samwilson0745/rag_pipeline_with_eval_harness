import os
from langchain_ollama import OllamaLLM

host = os.getenv("OLLAMA_HOST", "localhost")
llm = OllamaLLM(model="phi", base_url=f"http://{host}:11434")

MAX_CONTEXT_CHARS = 3000 # safe limit for phi on 8GB

def build_context(chunks: list[dict]) -> str:
    context = ""
    for i, chunk in enumerate(chunks):
        snippet = chunk["text"][:600]
        source = chunk.get("source", "unknown")
        context += f"[{i+1}] (from {source}):\n{snippet}\n\n"
        if len(context) > MAX_CONTEXT_CHARS:
            break
    return context.strip()

def generate_answer(question: str, chunks: list[dict]) -> dict:
    context = build_context(chunks)
    
    prompt = f"""You are a research assistant. Answer the question using ONLY 
the provided context. If the context doesn't contain the answer, say 
"I don't have enough context to answer this."

Context:
{context}

Question: {question}

Answer:"""

    answer = llm.invoke(prompt)
    
    sources = list(set([
        f"{c.get('source', 'unknown')} p.{c.get('page', '?')}" 
        for c in chunks
    ]))
    
    return {
        "answer": answer.strip(),
        "sources": sources,
        "chunks_used": len(chunks)
    }