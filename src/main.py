import argparse
import os

from build_context import build_context
from embeddings import create_embeddings
from establish_connection import create_qdrant_client
from fetch_files import read_document, fetch_files
from generate_user_response import call_llm
from qdrant_client import QdrantClient, models
from query_llm import query_llm
from search import query
from store_embedding_to_db import store_data_to_embeddings


def ingest_documents(client: QdrantClient, base_collection_name: str) -> None:
    vector_collection_name = f"{base_collection_name}_vector"
    keyword_collection_name = f"{base_collection_name}_keyword"

    for file_path in fetch_files().iterdir():
        if not file_path.is_file():
            continue
        print("---", file_path.name)
        content = read_document(file_path)
        vectors, chunks = create_embeddings(content)
        store_data_to_embeddings(
            client,
            vector_collection_name,
            chunks,
            document_id=file_path.name,
            vectors=vectors,
        )
        store_data_to_embeddings(
            client,
            keyword_collection_name,
            chunks,
            document_id=file_path.name,
        )


def answer_question(
    user_query: str,
    client: QdrantClient,
    base_collection_name: str,
) -> str:
    rewritten_query = query_llm(user_query)
    print("query-", rewritten_query)
    search_results = query(rewritten_query, client, base_collection_name)
    context = build_context(search_results)
    return call_llm(user_query, context)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the document RAG pipeline.")
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Embed and store documents without asking a question.",
    )
    arguments = parser.parse_args()

    client = create_qdrant_client()
    base_collection_name = os.getenv("BASE_COLLECTION_NAME")
    if not base_collection_name:
        raise RuntimeError(
            "Missing required environment variable: BASE_COLLECTION_NAME"
        )

    if arguments.ingest:
        ingest_documents(client, base_collection_name)
        return

    while True:
        user_query = input("What would you like to ask? ")
        normalized_query = user_query.strip()
        if normalized_query.casefold() == "exit":
            break
        if not normalized_query:
            print("Please enter a question or type 'exit' to quit.")
            continue
        print(answer_question(normalized_query, client, base_collection_name))


if __name__ == "__main__":
    main()
