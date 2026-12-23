import os
from pathlib import Path

import httpx

try:
    from dotenv import load_dotenv
except ModuleNotFoundError as error:
    if error.name != "dotenv":
        raise
    raise ImportError(
        "Missing dependency 'python-dotenv'. Install it with: "
        "python -m pip install -r requirements.txt"
    ) from error

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException, ResponseHandlingException


def create_qdrant_client() -> QdrantClient:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")

    qdrant_url = os.getenv("QDRANT_API")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")

    if not qdrant_url:
        raise RuntimeError("Missing required environment variable: QDRANT_API")
    if not qdrant_api_key:
        raise RuntimeError("Missing required environment variable: QDRANT_API_KEY")

    try:
        client = QdrantClient(
            url=qdrant_url, api_key=qdrant_api_key, cloud_inference=True, timeout=60.0
        )
        client.get_collections()
        return client
    except (ApiException, httpx.HTTPError) as error:
        cause = error.source if isinstance(error, ResponseHandlingException) else error
        raise ConnectionError(f"Qdrant connection failed: {cause}") from cause
