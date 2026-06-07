import os
from langchain_ollama import OllamaEmbeddings

def get_embedder():
    host = os.getenv("OLLAMA_HOST", "localhost")
    return OllamaEmbeddings(
        model="nomic-embed-text",
        base_url=f"http://{host}:11434"
    )