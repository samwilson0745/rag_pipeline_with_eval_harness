from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from app.core.vectorstore import COLLECTION_NAME
from app.core.embedder import get_embedder

import os
host = os.getenv("QDRANT_HOST", "localhost")

def dense_search(client: QdrantClient, embedder, query: str, top_k: int = 20):
    vector = embedder.embed_query(query)
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=top_k
    ).points
    return results

def bm25_search(all_chunks: list[dict], query: str, top_k: int = 20):
    tokenized_corpus = [c["text"].lower().split() for c in all_chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [(all_chunks[i], scores[i]) for i in top_indices]

def reciprocal_rank_fusion(dense_results, bm25_results, top_n: int = 5, k: int = 60):
    scores = {}
    
    # Score from dense results
    for rank, result in enumerate(dense_results):
        doc_id = result.payload["text"][:50]  # use text snippet as key
        scores[doc_id] = scores.get(doc_id, {"score": 0, "payload": result.payload})
        scores[doc_id]["score"] += 1 / (k + rank + 1)

    # Score from BM25 results
    for rank, (chunk, _) in enumerate(bm25_results):
        doc_id = chunk["text"][:50]
        if doc_id not in scores:
            scores[doc_id] = {"score": 0, "payload": chunk}
        scores[doc_id]["score"] += 1 / (k + rank + 1)

    # Sort by combined score
    sorted_results = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
    return [r["payload"] for r in sorted_results[:top_n]]

def hybrid_retrieve(question: str, top_n: int = 5):
    
    client = QdrantClient(host=host, port=6333)
    embedder = get_embedder()

    # Fetch all chunks for BM25 (small corpus, fine to do this)
    all_points = client.scroll(
        collection_name=COLLECTION_NAME,
        limit=2000,
        with_payload=True,
        with_vectors=False
    )[0]
    all_chunks = [p.payload for p in all_points]

    dense_results = dense_search(client, embedder, question, top_k=20)
    bm25_results = bm25_search(all_chunks, question, top_k=20)
    final_chunks = reciprocal_rank_fusion(dense_results, bm25_results, top_n=top_n)

    print(f"Retrieved {len(final_chunks)} chunks via hybrid search")
    return final_chunks