import sys
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import embeddings
from fetch_files import read_document
import main
from build_context import build_context
from generate_user_response import call_llm
from query_llm import query_llm
import search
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
    def test_answer_question_rewrites_once_and_searches_the_rewritten_query(self):
        client = object()
        with (
            patch("main.query_llm", return_value="rewritten query") as rewrite,
            patch("main.query", return_value=[]) as search_query,
            patch("main.build_context", return_value="context"),
            patch("main.call_llm", return_value="answer") as generate,
            patch("builtins.print"),
        ):
            answer = main.answer_question("original query", client, "collection")

        self.assertEqual(answer, "answer")
        rewrite.assert_called_once_with("original query")
        search_query.assert_called_once_with(
            "rewritten query",
            client,
            "collection",
        )
        generate.assert_called_once_with("original query", "context")

    def test_main_query_mode_does_not_ingest_documents(self):
        client = object()
        with (
            patch(
                "main.argparse.ArgumentParser.parse_args",
                return_value=SimpleNamespace(ingest=False),
            ),
            patch("main.create_qdrant_client", return_value=client),
            patch("main.os.getenv", return_value="collection"),
            patch("builtins.input", side_effect=["question", "exit"]),
            patch("main.ingest_documents") as ingest,
            patch("main.answer_question", return_value="answer") as answer_question,
            patch("builtins.print"),
        ):
            main.main()

        ingest.assert_not_called()
        answer_question.assert_called_once_with("question", client, "collection")

    def test_main_keeps_asking_until_exit(self):
        client = object()
        with (
            patch(
                "main.argparse.ArgumentParser.parse_args",
                return_value=SimpleNamespace(ingest=False),
            ),
            patch("main.create_qdrant_client", return_value=client),
            patch("main.os.getenv", return_value="collection"),
            patch(
                "builtins.input",
                side_effect=["first question", " second question ", " EXIT "],
            ),
            patch("main.answer_question", side_effect=["answer 1", "answer 2"]) as answer,
            patch("builtins.print"),
        ):
            main.main()

        self.assertEqual(
            answer.call_args_list,
            [
                call("first question", client, "collection"),
                call("second question", client, "collection"),
            ],
        )

    def test_main_skips_blank_input_until_exit(self):
        with (
            patch(
                "main.argparse.ArgumentParser.parse_args",
                return_value=SimpleNamespace(ingest=False),
            ),
            patch("main.create_qdrant_client", return_value=object()),
            patch("main.os.getenv", return_value="collection"),
            patch("builtins.input", side_effect=["   ", "exit"]),
            patch("main.answer_question") as answer,
            patch("builtins.print") as print_message,
        ):
            main.main()

        answer.assert_not_called()
        print_message.assert_called_once_with(
            "Please enter a question or type 'exit' to quit."
        )

    def test_main_ingest_mode_ingests_without_prompting(self):
        client = object()
        with (
            patch(
                "main.argparse.ArgumentParser.parse_args",
                return_value=SimpleNamespace(ingest=True),
            ),
            patch("main.create_qdrant_client", return_value=client),
            patch("main.os.getenv", return_value="collection"),
            patch("main.ingest_documents") as ingest,
            patch("builtins.input") as user_input,
        ):
            main.main()

        ingest.assert_called_once_with(client, "collection")
        user_input.assert_not_called()

    def test_query_rewriter_requests_only_a_constrained_query_rewrite(self):
        response = SimpleNamespace(output_text="Hrithik Roshan birth date")
        client = Mock()
        client.responses.create.return_value = response

        with patch("query_llm.OpenAI", return_value=client):
            rewritten = query_llm("When was Hrithik Roshan born?")

        self.assertEqual(rewritten, "Hrithik Roshan birth date")
        request = client.responses.create.call_args.kwargs
        self.assertIn("Do not answer the", request["instructions"])
        self.assertIn("When was Hrithik Roshan born?", request["input"])

    def test_cleaner_groups_paragraphs_and_keeps_headings_with_content(self):
        self.assertEqual(
            embeddings.clean_and_split_paragraphs(
                "# Biography\n\nFirst.\n\n## Career\n\nSecond."
            ),
            ["# Biography\n\nFirst.\n\n## Career\n\nSecond."],
        )

    def test_cleaner_splits_large_sections_with_two_unit_overlap(self):
        paragraphs = [
            f"Paragraph {number}: {'x' * 280}."
            for number in range(1, 11)
        ]
        chunks = embeddings.clean_and_split_paragraphs(
            "# Large section\n\n" + "\n\n".join(paragraphs)
        )

        self.assertGreater(len(chunks), 1)
        first_paragraphs = chunks[0].split("\n\n")[1:]
        second_paragraphs = chunks[1].split("\n\n")[1:]
        self.assertEqual(second_paragraphs[:2], first_paragraphs[-2:])
        self.assertIn(paragraphs[-1], chunks[-1])
        self.assertTrue(
            all(len(chunk) <= embeddings.CHUNK_TARGET_CHARACTERS for chunk in chunks)
        )

    def test_cleaner_splits_oversized_paragraphs_without_exceeding_target(self):
        sentences = [
            f"Sentence {number}: {'x' * 900}."
            for number in range(1, 4)
        ]
        chunks = embeddings.clean_and_split_paragraphs(
            "# Long section\n\n" + " ".join(sentences)
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(
            all(len(chunk) <= embeddings.CHUNK_TARGET_CHARACTERS for chunk in chunks)
        )
        self.assertTrue(all(sentence in "\n\n".join(chunks) for sentence in sentences))

    def test_read_document_preserves_word_heading_styles(self):
        document_xml = """\
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Biography</w:t></w:r></w:p>
    <w:p><w:r><w:t>First paragraph.</w:t></w:r></w:p>
    <w:p><w:r><w:t>1. Career</w:t></w:r></w:p>
  </w:body>
</w:document>
"""
        with TemporaryDirectory() as directory:
            document_path = Path(directory) / "sample.docx"
            with ZipFile(document_path, "w") as document:
                document.writestr("word/document.xml", document_xml)

            self.assertEqual(
                read_document(document_path),
                "# Biography\n\nFirst paragraph.\n\n# 1. Career",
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
