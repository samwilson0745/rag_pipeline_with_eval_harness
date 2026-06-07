from app.core.embedder import get_embedder
from app.core.vectorstore import get_client, COLLECTION_NAME

embedder = get_embedder()
client = get_client()

query = "What is the attention mechanism in transformers?"
vector = embedder.embed_query(query)

# Change client.search to client.query_points
results = client.query_points(
    collection_name=COLLECTION_NAME,
    query=vector,       # <-- Changed from query_vector=vector
    limit=3
).points                # <-- Note the trailing .points

for r in results:
    print(f"\n--- Score: {r.score:.3f} | Source: {r.payload['source']} p.{r.payload['page']} ---")
    print(r.payload['text'][:300])
