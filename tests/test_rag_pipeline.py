import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import embeddings
import search
from build_context import build_context
from generate_user_response import call_llm
from store_embedding_to_db import store_embedding


class FakeQdrantClient:
    def __init__(self):
        self.points = []
        self.deleted_filter = None
        self.query_arguments = None
        self.payload_schema = {}
        self.created_indexes = {}

    def collection_exists(self, collection_name):
        return bool(collection_name)

    def get_collection(self, collection_name):
        return SimpleNamespace(
            name=collection_name,
            payload_schema=self.payload_schema,
        )

    def create_payload_index(self, **kwargs):
        field_name = kwargs["field_name"]
        field_schema = kwargs["field_schema"]
        self.created_indexes[field_name] = field_schema
        self.payload_schema[field_name] = SimpleNamespace(data_type=field_schema)

    def upsert(self, **kwargs):
        self.points = kwargs["points"]

    def delete(self, **kwargs):
        self.deleted_filter = kwargs["points_selector"]

    def query_points(self, **kwargs):
        self.query_arguments = kwargs
        return SimpleNamespace(
            points=[
                SimpleNamespace(
                    payload={
                        "text": "matched chunk",
                        "document_id": "doc-1",
                        "chunk_index": 0,
                    },
                    score=0.9,
                )
            ]
        )


class RagPipelineTests(unittest.TestCase):
    def test_cleaner_keeps_paragraphs_as_separate_chunks(self):
        self.assertEqual(
            embeddings.clean_and_split_paragraphs("First.\n\nSecond."),
            ["First.", "Second."],
        )

    def test_embedding_api_errors_propagate(self):
        failing_client = SimpleNamespace(
            models=SimpleNamespace(
                embed_content=Mock(side_effect=RuntimeError("embedding unavailable"))
            )
        )
        with patch.object(embeddings, "client", failing_client):
            with self.assertRaisesRegex(RuntimeError, "embedding unavailable"):
                embeddings.create_embedding("query")

    def test_ingestion_uses_stable_ids_and_removes_obsolete_chunks(self):
        client = FakeQdrantClient()
        vectors = [[0.1] * embeddings.EMBEDDING_DIMENSION for _ in range(2)]

        store_embedding(client, "collection", vectors, ["one", "two"], "doc-1")
        first_ids = [point.id for point in client.points]
        store_embedding(client, "collection", vectors, ["one", "two"], "doc-1")

        self.assertEqual([point.id for point in client.points], first_ids)
        self.assertEqual(
            set(client.created_indexes),
            {"document_id", "chunk_index"},
        )
        store_embedding(client, "collection", vectors[:1], ["one"], "doc-1")
        self.assertEqual(client.deleted_filter.must[1].range.gte, 1)

    def test_search_passes_a_single_embedding_vector_to_qdrant(self):
        client = FakeQdrantClient()
        vector = [0.2] * embeddings.EMBEDDING_DIMENSION

        with patch.object(search, "create_embedding", return_value=vector):
            results = search.query("question", client, "collection")

        self.assertEqual(client.query_arguments["query"], vector)
        self.assertEqual(
            results,
            [
                {
                    "item": "matched chunk",
                    "score": 0.9,
                    "document_id": "doc-1",
                    "chunk_index": 0,
                }
            ],
        )

    def test_build_context_filters_scores_and_adds_paragraph_citations(self):
        context = build_context(
            [
                {
                    "item": "Include this passage.",
                    "score": 0.41,
                    "document_id": "doc-1",
                    "chunk_index": 1,
                },
                {
                    "item": "Exclude threshold score.",
                    "score": 0.4,
                    "document_id": "doc-1",
                    "chunk_index": 2,
                },
                {
                    "item": "Exclude lower score.",
                    "score": 0.2,
                    "document_id": "doc-1",
                    "chunk_index": 3,
                },
            ]
        )

        self.assertEqual(
            context,
            "[Source: doc-1, Paragraph 2]\nInclude this passage.",
        )

    def test_build_context_returns_empty_string_when_nothing_qualifies(self):
        self.assertEqual(
            build_context([{"item": "Too weak.", "score": 0.4}]),
            "",
        )

    def test_llm_receives_context_and_returns_generated_text(self):
        response = SimpleNamespace(output_text="Hrithik Roshan is 52.")
        client = Mock()
        client.responses.create.return_value = response

        with patch("generate_user_response.OpenAI", return_value=client):
            answer = call_llm(
                "How old is Hrithik Roshan?",
                "[Source: hrithik-roshan-bio, Paragraph 1]\nBorn 10 January 1974.",
            )

        self.assertEqual(answer, "Hrithik Roshan is 52.")
        request = client.responses.create.call_args.kwargs
        self.assertIn("Current date and local time:", request["input"])
        self.assertIn("Born 10 January 1974.", request["input"])


if __name__ == "__main__":
    unittest.main()
