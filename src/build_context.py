def build_context(content: list[dict[str, object]]) -> str:
    context_items = []

    for result in content:
        score = result.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise TypeError("Each search result must have a numeric score")
        if score <= 0.4:
            continue

        item = result.get("item")
        if not isinstance(item, str):
            raise TypeError("Each search result must have text in 'item'")
        if not item.strip():
            continue

        document_id = result.get("document_id")
        source = (
            document_id.strip()
            if isinstance(document_id, str) and document_id.strip()
            else "unknown source"
        )

        chunk_index = result.get("chunk_index")
        if isinstance(chunk_index, int) and not isinstance(chunk_index, bool):
            paragraph = f"Paragraph {chunk_index + 1}"
        else:
            paragraph = "Paragraph unknown"

        context_items.append(f"[Source: {source}, {paragraph}]\n{item.strip()}")

    return "\n\n".join(context_items)
