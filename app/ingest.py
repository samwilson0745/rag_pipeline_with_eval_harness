from app.core.loader import load_pdfs
from app.core.chunker import chunk_documents
from app.core.embedder import get_embedder
from app.core.vectorstore import get_client, create_collection, upsert_chunks

def main():
    print("=== Step 1: Loading PDFs ===")
    docs = load_pdfs("data/papers")

    print("\n=== Step 2: Chunking ===")
    chunks = chunk_documents(docs)

    print("\n=== Step 3: Embedding + storing ===")
    embedder = get_embedder()
    client = get_client()
    create_collection(client)
    upsert_chunks(client, chunks, embedder)
    print("\n✅ Ingestion complete!")

if __name__ == "__main__":
    main()