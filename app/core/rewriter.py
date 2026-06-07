import os
from langchain_ollama import OllamaLLM

host = os.getenv("OLLAMA_HOST", "localhost")
llm = OllamaLLM(model="phi", base_url=f"http://{host}:11434")

def rewrite_query(question: str) -> str:
    prompt = f"""Write a short technical paragraph (3-4 sentences) that would 
    directly answer this question. Be specific and use technical terms.

    Question: {question}

    Paragraph:"""
    
    hypothetical_doc = llm.invoke(prompt)
    print(f"Original query: {question}")
    print(f"HyDE rewrite: {hypothetical_doc[:150]}...")
    return hypothetical_doc