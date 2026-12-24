import re
import unicodedata

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client()
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 768
CHUNK_TARGET_CHARACTERS = 2000
CHUNK_OVERLAP_UNITS = 2
_MARKDOWN_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+")


def _split_long_paragraph(paragraph: str, max_characters: int) -> list[str]:
    if len(paragraph) <= max_characters:
        return [paragraph]

    pieces = []
    current = ""
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    for sentence in sentences:
        if len(sentence) > max_characters:
            words = sentence.split()
            sentence_pieces = []
            word_piece = ""
            for word in words:
                word_parts = [
                    word[index : index + max_characters]
                    for index in range(0, len(word), max_characters)
                ]
                for word_part in word_parts:
                    candidate = f"{word_piece} {word_part}".strip()
                    if word_piece and len(candidate) > max_characters:
                        sentence_pieces.append(word_piece)
                        word_piece = word_part
                    else:
                        word_piece = candidate
            if word_piece:
                sentence_pieces.append(word_piece)
        else:
            sentence_pieces = [sentence]

        for sentence_piece in sentence_pieces:
            candidate = f"{current} {sentence_piece}".strip()
            if current and len(candidate) > CHUNK_TARGET_CHARACTERS:
                pieces.append(current)
                current = sentence_piece
            else:
                current = candidate

    if current:
        pieces.append(current)
    return pieces


def _chunk_large_section(section: list[str]) -> list[str]:
    heading = section[0] if _MARKDOWN_HEADING.match(section[0]) else None
    paragraphs = section[1:] if heading else section
    paragraph_limit = CHUNK_TARGET_CHARACTERS - len(heading or "") - 2
    units = [
        piece
        for paragraph in paragraphs
        for piece in _split_long_paragraph(paragraph, paragraph_limit)
    ]
    if not units:
        return ["\n\n".join(section)]

    chunks = []
    start = 0
    while start < len(units):
        overlap = units[max(0, start - CHUNK_OVERLAP_UNITS) : start]
        while overlap and len(
            "\n\n".join(([heading] if heading else []) + overlap + [units[start]])
        ) > CHUNK_TARGET_CHARACTERS:
            overlap = overlap[1:]
        current = ([heading] if heading else []) + overlap
        end = start

        while end < len(units):
            candidate = current + [units[end]]
            if end > start and len("\n\n".join(candidate)) > CHUNK_TARGET_CHARACTERS:
                break
            current.append(units[end])
            end += 1

        chunks.append("\n\n".join(current))
        start = end

    return chunks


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
    text = re.sub(
        r"(?m)^(#{1,6}\s+.+)$",
        r"\n\n\1\n\n",
        text,
    )

    paragraphs = [
        re.sub(r"\s+", " ", paragraph).strip()
        for paragraph in re.split(r"\n[ \t]*\n+", text)
        if paragraph.strip()
    ]
    sections = []
    section = []
    for paragraph in paragraphs:
        if _MARKDOWN_HEADING.match(paragraph) and section:
            sections.append(section)
            section = []
        section.append(paragraph)
    if section:
        sections.append(section)

    chunks = []
    pending = []
    for section in sections:
        section_size = len("\n\n".join(section))
        pending_size = len("\n\n".join(pending + section)) if pending else section_size
        if section_size <= CHUNK_TARGET_CHARACTERS:
            if pending and pending_size > CHUNK_TARGET_CHARACTERS:
                chunks.append("\n\n".join(pending))
                pending = []
            pending.extend(section)
        else:
            if pending:
                chunks.append("\n\n".join(pending))
                pending = []
            chunks.extend(_chunk_large_section(section))

    if pending:
        chunks.append("\n\n".join(pending))

    return chunks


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
