import re
import unicodedata

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client()
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 768


def clean_and_split_paragraphs(data: str) -> list[str]:
    if not isinstance(data, str):
        raise TypeError("data must be a string")

    text = unicodedata.normalize("NFC", data).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\[\s*\d+\s*\]", "", text)

    def remove_pronunciation_guide(match: re.Match[str]) -> str:
        pronunciation = match.group(1)
        if any("\u0250" <= character <= "\u02ff" for character in pronunciation):
            return ""
        return match.group(0)

    text = re.sub(
        r"\(\s*[^():\n]{1,32}:\s*\[([^\]\n]+)\]\s*\)",
        remove_pronunciation_guide,
        text,
    )
    text = "".join(
        character
        for character in text
        if character in "\n\t" or unicodedata.category(character) != "Cc"
    )
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)

    paragraphs = re.split(r"\n[ \t]*\n+", text)
    return [
        re.sub(r"\s+", " ", paragraph).strip()
        for paragraph in paragraphs
        if paragraph.strip()
    ]


def _embed_texts(texts: list[str]) -> list[list[float]]:
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMENSION),
    )
    embeddings = result.embeddings or []
    if len(embeddings) != len(texts):
        raise RuntimeError(
            f"Expected {len(texts)} embeddings, received {len(embeddings)}"
        )

    vectors = []
    for embedding in embeddings:
        if embedding.values is None:
            raise RuntimeError("Embedding response did not contain vector values")
        vector = list(embedding.values)
        if len(vector) != EMBEDDING_DIMENSION:
            raise RuntimeError(
                f"Expected an embedding with {EMBEDDING_DIMENSION} dimensions, "
                f"received {len(vector)}"
            )
        vectors.append(vector)
    return vectors


def create_embeddings(data: str) -> tuple[list[list[float]], list[str]]:
    paragraphs = clean_and_split_paragraphs(data)
    if not paragraphs:
        raise ValueError("Cannot create embeddings for empty text")
    return _embed_texts(paragraphs), paragraphs


def create_embedding(data: str) -> list[float]:
    paragraphs = clean_and_split_paragraphs(data)
    if not paragraphs:
        raise ValueError("Cannot create an embedding for empty text")
    return _embed_texts(["\n\n".join(paragraphs)])[0]
