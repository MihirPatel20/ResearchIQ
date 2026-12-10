import hashlib
import json
import os
import time
from pathlib import Path
from typing import List, Literal, Sequence, Type

from google import genai
from google.genai import types
from pydantic import BaseModel

from src import config

_client = None
RETRY_CODES = {429, 500, 503}


def _c():
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _client


def _retry(fn, attempts: int = 5):
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:
            if getattr(e, "code", None) not in RETRY_CODES or i == attempts - 1:
                raise
            time.sleep(2 ** i)  # 1, 2, 4, 8 s


def generate_text(
    prompt: str,
    system: str = "",
    images: Sequence[str] = (),
    temperature: float = 0.0,
) -> str:
    """images = absolute PNG paths, attached before the prompt in the given order."""
    if config.MOCK:
        return "Mock answer [S1]."
    parts = [
        types.Part.from_bytes(data=Path(p).read_bytes(), mime_type="image/png")
        for p in images
    ] + [prompt]
    cfg = types.GenerateContentConfig(
        system_instruction=system or None,
        temperature=temperature,
    )
    r = _retry(
        lambda: _c().models.generate_content(
            model=config.GEMINI_MODEL, contents=parts, config=cfg
        )
    )
    return r.text or ""


def generate_json(prompt: str, schema: Type[BaseModel], system: str = "") -> BaseModel:
    if config.MOCK:
        from src.schema import AgentPlan

        if schema is AgentPlan:
            return AgentPlan(route="factual")
        return schema()
    cfg = types.GenerateContentConfig(
        system_instruction=system or None,
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=schema,
    )
    r = _retry(
        lambda: _c().models.generate_content(
            model=config.GEMINI_MODEL, contents=prompt, config=cfg
        )
    )
    return r.parsed if r.parsed is not None else schema.model_validate_json(r.text)


def embed(texts: List[str], task: Literal["document", "query"]) -> List[List[float]]:
    if config.MOCK:
        return [[0.0] * 3072 for _ in texts]
    task_type = "RETRIEVAL_DOCUMENT" if task == "document" else "RETRIEVAL_QUERY"
    out: List[List[float]] = []
    for i in range(0, len(texts), 50):  # batches of 50
        batch = texts[i : i + 50]
        r = _retry(
            lambda: _c().models.embed_content(
                model=config.EMBEDDING_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            )
        )
        out += [e.values for e in r.embeddings]
    return out


def caption_image(image_path: str, prompt: str) -> str:
    """Cached by the PNG's SHA-1, so re-ingesting costs no API calls."""
    if config.MOCK:
        return "Mock figure caption."
    data = Path(image_path).read_bytes()
    key = hashlib.sha1(data).hexdigest()
    cache_p = config.CAPTION_CACHE_PATH
    cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    if key not in cache:
        cache[key] = generate_text(prompt, images=[image_path])
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return cache[key]