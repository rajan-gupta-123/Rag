from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def query_llm(user_query: str) -> str:
    if not user_query.strip():
        raise ValueError("Search query must not be empty")

    response = OpenAI().responses.create(
        model="gpt-6-luna",
        instructions="""Rewrite the user's input as a concise, standalone search query.
Preserve the user's intent, named entities, dates, and constraints. Do not answer the
question, add facts, or broaden the request. Return only the rewritten query, without
quotes or explanation.""",
        input=f"User query: {user_query}",
    )
    if not response.output_text:
        raise RuntimeError("The language model returned an empty response")
    return response.output_text
