"""Read and update the shared paper catalogue."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

from src import config
from src.schema import PaperRecord

_lock = RLock()
_mock_papers: dict[str, PaperRecord] = {}


def load() -> list[PaperRecord]:
    path = config.CATALOGUE_PATH
    with _lock:
        content = path.read_text(encoding="utf-8-sig").strip() if path.exists() else ""
        records = [PaperRecord.model_validate(record) for record in json.loads(content or "[]")]
        if config.MOCK:
            papers = {paper.paper_id: paper for paper in records}
            papers.update(_mock_papers)
            return list(papers.values())
        return records


def get(paper_id: str) -> PaperRecord:
    for record in load():
        if record.paper_id == paper_id:
            return record
    raise KeyError(f"Unknown paper ID: {paper_id}")


def next_paper_id() -> str:
    numbers = [
        int(record.paper_id[5:])
        for record in load()
        if record.paper_id.startswith("paper") and record.paper_id[5:].isascii()
        and record.paper_id[5:].isdigit()
    ]
    return f"paper{max(numbers, default=0) + 1}"


def add_paper(record: PaperRecord) -> None:
    path = config.CATALOGUE_PATH
    with _lock:
        if config.MOCK:
            _mock_papers[record.paper_id] = record
            return
        papers = {paper.paper_id: paper for paper in load()}
        papers[record.paper_id] = record
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8",
                                    suffix=".json", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump([paper.model_dump() for paper in papers.values()], stream,
                          indent=2, ensure_ascii=False)
                stream.write("\n")
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
