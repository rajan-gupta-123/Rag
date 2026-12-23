import os

from embeddings import create_embeddings
from establish_connection import create_qdrant_client
from store_embedding_to_db import store_embedding
from search import query
from build_context import build_context
from generate_user_response import call_llm

data = """Hritik Rakesh Nagrath[1] (born 10 January 1974), known professionally as Hrithik Roshan (Hindi: [ˈɾɪt̪ɪk ɾoːʃən][2]), is an Indian actor and producer who works in Hindi cinema. Referred to as the millennial superstar,[3] he has portrayed a variety of characters and is known for his dancing skills. One of the highest-paid actors in India, he has won many awards, including six Filmfare Awards, of which four were for Best Actor. Starting from 2012, he has appeared in Forbes India's Celebrity 100 several times based on his income and popularity."""


def main() -> None:
    client = create_qdrant_client()
    collection_name = os.getenv("COLLECTION_NAME")
    if not collection_name:
        raise RuntimeError("Missing required environment variable: COLLECTION_NAME")

    vectors, chunks = create_embeddings(data)
    store_embedding(
        client,
        collection_name,
        vectors,
        chunks,
        document_id="hrithik-roshan-bio",
    )

    user_query = input("What would you like to ask? ")
    search_results = query(user_query, client, collection_name)
    print("search_results",search_results)
    context = build_context(search_results)
    print(type)
    answer = call_llm(user_query, context)
    print(answer)


if __name__ == "__main__":
    main()
