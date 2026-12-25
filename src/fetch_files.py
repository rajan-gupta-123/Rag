from pathlib import Path
import re
import sys
from xml.etree import ElementTree
from zipfile import ZipFile

from embeddings import create_embeddings


def read_document(file_path: Path) -> str:
    if file_path.suffix.lower() != ".docx":
        return file_path.read_text(encoding="utf-8")

    with ZipFile(file_path) as document:
        content = document.read("word/document.xml")

    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    root = ElementTree.fromstring(content)
    paragraphs = []
    for paragraph in root.findall(".//w:p", namespace):
        text = "".join(
            item.text or "" for item in paragraph.findall(".//w:t", namespace)
        ).strip()
        if not text:
            continue

        style = paragraph.find("./w:pPr/w:pStyle", namespace)
        style_name = (
            style.get(f"{{{namespace['w']}}}val", "")
            if style is not None
            else ""
        )
        heading = re.fullmatch(r"Heading\s*([1-6])", style_name, re.IGNORECASE)
        if heading:
            text = f"{'#' * int(heading.group(1))} {text}"
        elif re.match(r"^\d+(?:\.\d+)*[.)]?\s+\S", text):
            text = f"# {text}"
        paragraphs.append(text)

    return "\n\n".join(paragraphs)


def fetch_files():

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    directory = Path(__file__).resolve().parent.parent / "docs"
    return directory
    

