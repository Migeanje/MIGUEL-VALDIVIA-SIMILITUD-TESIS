"""Synthetic OpenAlex topics, their download and the project they are assigned in, for the tests
of the topic assignment (T25, second slice).

The project is the app's synthetic one (``tests/unit/app/app_artifacts.py``: snapshot ``S1``, 14
theses of three programs, the winner's document vectors and the stand-in encoder), written under
pytest's temporary directory. The invented topics use the words that the stand-in encoder counts
on each topic's axis, so a thesis lands on the topic of its words.
"""

import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_APP_TESTS = Path(__file__).resolve().parents[1] / "app"
if str(_APP_TESTS) not in sys.path:
    sys.path.insert(0, str(_APP_TESTS))

from app_artifacts import (  # noqa: E402
    CONFIG,
    SNAPSHOT,
    THESES,
    WINNER_MODEL,
    FakeCounter,
    FakeEncoder,
    Project,
    load_fake_counter,
    load_fake_encoder,
    make_project,
    thesis_vector,
)

from thematic_redundancy.app.query import ProposalEncoder  # noqa: E402
from thematic_redundancy.reference.openalex_topics import (  # noqa: E402
    DataFile,
    TopicsManifest,
    encode_topics,
)
from thematic_redundancy.representation.chunker import MaxTokenCounter  # noqa: E402

__all__ = [
    "CONFIG",
    "DOWNLOAD_ID",
    "SNAPSHOT",
    "THESES",
    "WINNER_MODEL",
    "Download",
    "FakeEncoder",
    "Project",
    "load_fake_counter",
    "load_fake_encoder",
    "make_project",
    "proposal_encoder",
    "subfield",
    "synthetic_topics",
    "thesis_vector",
    "topic_record",
    "write_download",
]

DOWNLOAD_ID = "20261106T232105Z"


def proposal_encoder() -> ProposalEncoder:
    """The stand-in model and tokenizers as the app's query view holds them."""
    return ProposalEncoder(
        encoder=FakeEncoder(WINNER_MODEL),
        counter=MaxTokenCounter(tuple(FakeCounter(model) for model in CONFIG.embedding.models)),
        max_tokens=CONFIG.chunking.max_tokens,
        seconds=0.0,
    )


def subfield(number: int, name: str) -> dict[str, str]:
    return {"id": f"https://openalex.org/subfields/{number}", "display_name": name}


def topic_record(
    number: int,
    name: str,
    description: str,
    *,
    subfield_number: int = 2200,
    subfield_name: str = "Subcampo inventado",
    field_name: str = "Campo inventado",
    domain_name: str = "Dominio inventado",
) -> dict[str, Any]:
    """One topic record laid out as OpenAlex lays out its topics, with invented values."""
    return {
        "id": f"https://openalex.org/T{number}",
        "display_name": name,
        "description": description,
        "keywords": ["clave inventada"],
        "subfield": subfield(subfield_number, subfield_name),
        "field": {"id": "https://openalex.org/fields/22", "display_name": field_name},
        "domain": {"id": "https://openalex.org/domains/3", "display_name": domain_name},
        "works_count": 100,
    }


def synthetic_topics() -> list[dict[str, Any]]:
    """Four topics, listed out of numeric order. The words are those of the stand-in encoder's
    three topics: maintenance (axis 0), logistics (axis 1) and education (axis 2). The fourth
    topic holds one maintenance word, so it lies on axis 0 too, with a weaker text.
    """
    return [
        topic_record(
            90010,
            "Aprendizaje virtual",
            "estudiante educativo plataforma aprendizaje virtual",
            subfield_number=3300,
            subfield_name="Educación",
            field_name="Ciencias sociales",
            domain_name="Ciencias sociales",
        ),
        topic_record(
            90002,
            "Logística de almacén",
            "inventario demanda costo almacén logística",
            subfield_number=2200,
            subfield_name="Ingeniería industrial",
            field_name="Ingeniería",
            domain_name="Ciencias físicas",
        ),
        topic_record(
            90001,
            "Mantenimiento de planta",
            "equipo falla preventivo mantenimiento planta",
            subfield_number=2200,
            subfield_name="Ingeniería industrial",
            field_name="Ingeniería",
            domain_name="Ciencias físicas",
        ),
        topic_record(
            90004,
            "Equipos",
            "equipo",
            subfield_number=2210,
            subfield_name="Ingeniería mecánica",
            field_name="Ingeniería",
            domain_name="Ciencias físicas",
        ),
    ]


@dataclass(frozen=True)
class Download:
    """A written download of OpenAlex topics: its folders and its manifest."""

    download_id: str
    data_file: Path
    manifest_file: Path


def write_download(
    root: Path,
    records: list[dict[str, Any]],
    *,
    download_id: str = DOWNLOAD_ID,
    retrieved_at: datetime | None = None,
) -> Download:
    """Write ``records`` and their manifest as the Topics download command lays them out."""
    content = encode_topics(records)
    data_dir = root / "data" / "raw" / "openalex" / "topics" / download_id
    results_dir = root / "results" / "reference" / "openalex" / "topics" / download_id
    data_dir.mkdir(parents=True)
    results_dir.mkdir(parents=True)
    data_file = data_dir / "topics.jsonl"
    data_file.write_bytes(content)
    manifest = TopicsManifest(
        download_id=download_id,
        retrieved_at=retrieved_at or datetime(2026, 11, 6, 23, 21, 5, tzinfo=UTC),
        base_url="https://api.openalex.org",
        url="https://api.openalex.org/topics",
        query_parameters={"per-page": "200", "page": "1"},
        user_agent="synthetic",
        settings={},
        meta_count=len(records),
        records_written=len(records),
        distinct_ids=len({record["id"] for record in records}),
        pages=1,
        requests=1,
        data_files={
            "topics.jsonl": DataFile(
                path=data_file.relative_to(root).as_posix(),
                size_bytes=len(content),
                sha256=hashlib.sha256(content).hexdigest(),
            )
        },
        config_sha256="0" * 64,
        git_commit="a" * 40,
        git_dirty=(),
        versions={},
        seconds=1.0,
    )
    manifest_file = results_dir / "manifest.json"
    manifest_file.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return Download(download_id, data_file, manifest_file)


def lines_of(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
