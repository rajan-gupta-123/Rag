from qdrant_client import QdrantClient

from embeddings import create_embedding
from store_embedding_to_db import to_sparse_vector

RRF_K = 60
SEARCH_LIMIT = 5


def query(
    user_query: str,
    qdrant_client: QdrantClient,
    base_collection_name: str,
) -> list[dict[str, object]]:
    if not user_query.strip():
        raise ValueError("Search query must not be empty")
    if not base_collection_name:
        raise ValueError("base_collection_name must not be empty")

    dense_results = qdrant_client.query_points(
        collection_name=f"{base_collection_name}_vector",
        query=create_embedding(user_query),
        with_payload=True,
        limit=SEARCH_LIMIT,
    )
    sparse_results = qdrant_client.query_points(
        collection_name=f"{base_collection_name}_keyword",
        query=to_sparse_vector(user_query),
        with_payload=True,
        using="keywords",
        limit=SEARCH_LIMIT,
    )

    results_by_id: dict[str | int, dict[str, object]] = {}
    scores_by_id: dict[str | int, float] = {}
    for ranked_points in (dense_results.points, sparse_results.points):
        for rank, point in enumerate(ranked_points, start=1):
            point_id = point.id
            scores_by_id[point_id] = scores_by_id.get(point_id, 0.0) + (
                1.0 / (RRF_K + rank)
            )
            if point_id not in results_by_id:
                payload = point.payload or {}
                results_by_id[point_id] = {
                    "item": payload.get("text", "N/A"),
                    "document_id": payload.get("document_id"),
                    "chunk_index": payload.get("chunk_index"),
                }

    ranked_ids = sorted(
        scores_by_id,
        key=lambda point_id: scores_by_id[point_id],
        reverse=True,
    )
    return [
        {
            **results_by_id[point_id],
            "score": scores_by_id[point_id],
        }
        for point_id in ranked_ids[:SEARCH_LIMIT]
    ]
