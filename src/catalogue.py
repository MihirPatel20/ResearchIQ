"""Shared paper catalogue and batch curation CLI. Run python -m src.catalogue -h."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from threading import RLock
from urllib.parse import urlsplit

# Use the team's contracts when installed. Keep the offline module dependency-free.
try:
    from src.schema import PaperRecord
except ModuleNotFoundError as exc:
    if exc.name != "src.schema":
        raise

    @dataclass
    class PaperRecord:
        paper_id: str
        title: str
        file_path: str
        authors: str = ""
        year: int = 0
        source_url: str = ""
        license: str = ""
        summary: str = ""

        def model_dump(self):
            return asdict(self)

try:
    from src import config
    from src.config import ROOT, CATALOGUE_PATH
except ModuleNotFoundError as exc:
    if exc.name != "src.config":
        raise
    config = None
    ROOT = Path(__file__).resolve().parents[1]
    CATALOGUE_PATH = ROOT / os.getenv("CATALOGUE_PATH", "data/catalogue.json")


_mock_lock = RLock()
_mock_papers = {}


def atomic_json(path, value):
    """Replace a complete JSON snapshot, even on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as handle:
        tmp = Path(handle.name)
    try:
        tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def writer_lock():
    # SQLite supplies a crash-releasing, cross-process lock for read/modify/write.
    CATALOGUE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(CATALOGUE_PATH) + ".lock.sqlite", timeout=15)
    try:
        connection.execute("BEGIN IMMEDIATE")
        yield
    finally:
        connection.close()


def _load_disk():
    if not CATALOGUE_PATH.exists():
        return []
    content = CATALOGUE_PATH.read_text(encoding="utf-8-sig").strip()
    rows = json.loads(content or "[]")
    if not isinstance(rows, list):
        raise ValueError("Catalogue must be a JSON array")
    return [PaperRecord(**row) for row in rows]


def load():
    records = _load_disk()
    if config is not None and config.MOCK:
        with _mock_lock:
            papers = {paper.paper_id: paper for paper in records}
            papers.update(_mock_papers)
            return list(papers.values())
    return records


def get(paper_id):
    for paper in load():
        if paper.paper_id == paper_id:
            return paper
    raise KeyError(paper_id)


def next_paper_id():
    numbers = [int(p.paper_id[5:]) for p in load() if re.fullmatch(r"paper[0-9]+", p.paper_id)]
    return f"paper{max(numbers, default=0) + 1}"


def check_record(paper):
    if not re.fullmatch(r"[a-z0-9_]+", paper.paper_id) or not paper.title.strip():
        raise ValueError("Each paper needs a lowercase ID and a title")
    relative = Path(paper.file_path)
    if relative.is_absolute() or not (ROOT / relative).resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Use a repository-relative file_path")
    if not paper.file_path or "\\" in paper.file_path or ".." in relative.parts:
        raise ValueError("Use forward slashes and no parent traversal in file_path")


def save_records(records):
    if config is not None and config.MOCK:
        with _mock_lock:
            for paper in records:
                check_record(paper)
            _mock_papers.update({paper.paper_id: paper for paper in records})
        return
    with writer_lock():
        current = {p.paper_id: p for p in _load_disk()}
        for paper in records:
            check_record(paper)
            old = current.get(paper.paper_id)
            if old and old.file_path != paper.file_path:
                raise ValueError(f"{paper.paper_id} belongs to another file. Allocate a fresh ID.")
            current[paper.paper_id] = paper
        atomic_json(CATALOGUE_PATH, [p.model_dump() for p in current.values()])


def add_paper(record):
    """Public uploader API. Re-adding the same ID and path updates its metadata."""
    save_records([record])


def remove_paper(paper_id):
    """Remove one catalogue entry without changing the other records."""
    if config is not None and config.MOCK:
        with _mock_lock:
            _mock_papers.pop(paper_id, None)
        return
    with writer_lock():
        records = _load_disk()
        remaining = [paper.model_dump() for paper in records if paper.paper_id != paper_id]
        if len(remaining) != len(records):
            atomic_json(CATALOGUE_PATH, remaining)


def curate(manifest):
    """Validate the complete proposed collection before importing any records."""
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    rows = data["papers"]
    if not data["topic"].strip() or not 8 <= len(rows) <= 10:
        raise ValueError("Supply one topic and 8–10 papers")
    records, sites, ids, paths, urls = [], set(), set(), set(), set()
    visual_count = original_count = 0
    for row in rows:
        paper = PaperRecord(**row["record"])
        check_record(paper)
        site = row["source_site"].strip().casefold()
        url = urlsplit(paper.source_url)
        if not site or url.scheme not in {"http", "https"} or not url.hostname:
            raise ValueError(f"{paper.paper_id}: source site and public source URL required")
        if not (paper.authors.strip() and paper.license.strip() and paper.year > 0):
            raise ValueError(f"{paper.paper_id}: verify authors, year and licence")
        if paper.paper_id in ids or paper.file_path in paths or paper.source_url in urls:
            raise ValueError(f"{paper.paper_id}: duplicate ID, file or source URL")
        path = ROOT / paper.file_path
        if path.suffix.lower() != ".pdf" or not path.is_file():
            raise ValueError(f"{paper.paper_id}: local PDF missing")
        with path.open("rb") as pdf:
            if b"%PDF-" not in pdf.read(1024):
                raise ValueError(f"{paper.paper_id}: missing PDF header")
        for key in ("has_visuals", "original_research"):
            if type(row[key]) is not bool:
                raise ValueError(f"{key} must be true or false")
        visual_count += row["has_visuals"]
        original_count += row["original_research"]
        sites.add(site)
        ids.add(paper.paper_id)
        paths.add(paper.file_path)
        urls.add(paper.source_url)
        records.append(paper)
    if len(sites) < 2 or visual_count < 5 or original_count < 3:
        raise ValueError("Need 2 source sites, 5 papers with visuals and 3 original studies")
    save_records(records)
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--import-manifest", type=Path)
    args = parser.parse_args()
    if args.import_manifest:
        print(f"Imported {curate(args.import_manifest)} curated records")
    else:
        for item in load():
            print(item.paper_id, item.year, item.title)
