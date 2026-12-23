from datetime import datetime

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

def call_llm(user_query: str, context: str) -> str:
    current_time = datetime.now().astimezone()
    response = OpenAI().responses.create(
        model="gpt-6-luna",
        instructions="""You are a helpful assistant. Answer in clear, natural English.
Use the provided context as the source of factual information. You may perform simple,
deterministic calculations from facts in the context using the supplied current date,
but do not introduce outside facts. For an age question, calculate from the birth date
and current date, accounting for whether the birthday has occurred this year.
Greet the user according to the supplied local time. Cite the source and paragraph
provided with each supporting passage. If the context lacks the facts needed to answer,
say so politely. Synthesize relevant passages when needed.""",
        input=(
            f"Current date and local time: {current_time.isoformat()}\n"
            f"Question: {user_query}\n\n"
            f"Context:\n{context}"
        ),
    )
    if not response.output_text:
        raise RuntimeError("The language model returned an empty response")
    return response.output_text
