from qdrant_client import QdrantClient

from embeddings import create_embedding

def query(
    user_query: str,
    qdrant_client: QdrantClient,
    collection_name: str,
) -> list[dict[str, object]]:
    if not user_query.strip():
        raise ValueError("Search query must not be empty")
    if not collection_name:
        raise ValueError("collection_name must not be empty")

    query_embedding = create_embedding(user_query)
    results = qdrant_client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        with_payload=True,
        limit=5,
    )

    context = []
    for result in results.points:
        payload = result.payload or {}
        context.append(
            {
                "item": payload.get("text", "N/A"),
                "score": result.score,
                "document_id": payload.get("document_id"),
                "chunk_index": payload.get("chunk_index"),
            }
        )
    return context
