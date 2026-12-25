import hashlib
import re
import uuid

from qdrant_client import QdrantClient, models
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


def to_sparse_vector(text: str) -> models.SparseVector:
    tokens = re.findall(r"\w+", text.lower())
    counts = {}
    for token in tokens:
        idx = int.from_bytes(
            hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(),
            "big",
        ) % 100_000
        counts[idx] = counts.get(idx, 0.0) + 1.0
    indices = sorted(counts)
    return models.SparseVector(
        indices=indices,
        values=[counts[index] for index in indices],
    )


def store_data_to_embeddings(
    qdrant_client: QdrantClient,
    collection_name: str,
    content: list[str],
    document_id: str,
    vectors: list[list[float]] | None = None,
) -> None:
    if not collection_name:
        raise ValueError("collection_name must not be empty")
    if not document_id:
        raise ValueError("document_id must not be empty")
    if not content:
        raise ValueError("content must contain at least one document chunk")

    technique = collection_name.rsplit("_", 1)[-1].casefold()
    if technique not in {"keyword", "vector"}:
        raise ValueError("collection_name must end with '_keyword' or '_vector'")

    if technique == "vector":
        if vectors is None or len(vectors) != len(content):
            raise ValueError("Each document chunk must have exactly one embedding")
        for vector in vectors:
            if len(vector) != EMBEDDING_DIMENSION:
                raise ValueError(
                    f"Expected an embedding with {EMBEDDING_DIMENSION} dimensions"
                )
    elif vectors is not None:
        raise ValueError("Keyword collections do not accept dense embedding vectors")

    if not qdrant_client.collection_exists(collection_name):
        if technique == "keyword":
            qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config={},
                sparse_vectors_config={
                    "keywords": models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
        else:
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
    for index, chunk in enumerate(content):
        if technique == "keyword":
            point_vector = {"keywords": to_sparse_vector(chunk)}
        else:
            if vectors is None:
                raise ValueError("Vector collections require dense embedding vectors")
            point_vector = vectors[index]
        points.append(
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{index}")),
                vector=point_vector,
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
                    range=Range(gte=len(content)),
                ),
            ]
        ),
    )
