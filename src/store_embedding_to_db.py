import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    Range,
    VectorParams,
)

from embeddings import EMBEDDING_DIMENSION


def store_embedding(
    qdrant_client: QdrantClient,
    collection_name: str,
    vectors: list[list[float]],
    chunks: list[str],
    document_id: str,
) -> None:
    if not collection_name:
        raise ValueError("collection_name must not be empty")
    if not document_id:
        raise ValueError("document_id must not be empty")
    if not chunks or len(vectors) != len(chunks):
        raise ValueError("Each document chunk must have exactly one embedding")

    if not qdrant_client.collection_exists(collection_name):
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=EMBEDDING_DIMENSION,
                distance=Distance.COSINE,
            ),
        )

    payload_schema = qdrant_client.get_collection(collection_name).payload_schema or {}
    required_indexes = {
        "document_id": PayloadSchemaType.KEYWORD,
        "chunk_index": PayloadSchemaType.INTEGER,
    }
    for field_name, expected_schema in required_indexes.items():
        index_info = payload_schema.get(field_name)
        if index_info is None:
            qdrant_client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=expected_schema,
            )
        elif index_info.data_type != expected_schema:
            raise RuntimeError(
                f"Payload index {field_name!r} must use "
                f"{expected_schema.value!r}, not {index_info.data_type.value!r}"
            )

    points = []
    for index, (vector, chunk) in enumerate(zip(vectors, chunks)):
        if len(vector) != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Expected an embedding with {EMBEDDING_DIMENSION} dimensions"
            )
        points.append(
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{index}")),
                vector=vector,
                payload={
                    "document_id": document_id,
                    "chunk_index": index,
                    "text": chunk,
                },
            )
        )

    qdrant_client.upsert(collection_name=collection_name, points=points)
    qdrant_client.delete(
        collection_name=collection_name,
        points_selector=Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=document_id),
                ),
                FieldCondition(
                    key="chunk_index",
                    range=Range(gte=len(chunks)),
                ),
            ]
        ),
    )
