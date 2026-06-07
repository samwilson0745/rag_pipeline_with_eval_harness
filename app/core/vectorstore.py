from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from langchain_core.documents import Document
import uuid
import os
COLLECTION_NAME = "arxiv_papers"
VECTOR_SIZE = 768  # nomic-embed-text dimension

def get_client():
    host = os.getenv("QDRANT_HOST", "localhost")
    return QdrantClient(host=host, port=6333)

def create_collection(client: QdrantClient):
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
        )
        print(f"Created collection: {COLLECTION_NAME}")
    else:
        print(f"Collection already exists: {COLLECTION_NAME}")

def upsert_chunks(client: QdrantClient, chunks: list[Document], embedder):
    points = []
    for i, chunk in enumerate(chunks):
        vector = embedder.embed_query(chunk.page_content)
        points.append(PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "text": chunk.page_content,
                "source": chunk.metadata.get("source", "unknown"),
                "page": chunk.metadata.get("page", 0),
            }
        ))
        if (i + 1) % 20 == 0:
            print(f"  Embedded {i+1}/{len(chunks)} chunks...")

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Upserted {len(points)} chunks into Qdrant")