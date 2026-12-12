"""The logic of the assignment of theses to OpenAlex topics (T25, D17, U5, R7), with no file
access beyond the workbook object it builds: :mod:`.openalex_assign` reads and writes.

**A topic is a proposal.** A topic becomes the same :class:`~thematic_redundancy.app.query.Proposal`
that a person types in the app's query view, with its ``display_name`` as the title, its
``description`` as the abstract and no objectives (:func:`topic_proposal`); the topic's
``keywords`` are not used. :func:`represent_topics` then sends the topics, a block at a time,
through the same steps as :func:`~thematic_redundancy.app.query.represent`: a ficha per topic
(:func:`~thematic_redundancy.app.query.proposal_ficha`), T13's ``chunk_fichas``, the winner's
model and T14's ``pool_chunk_vectors``, taking each topic's ``section_mean`` vector. Only the
batch differs from ``represent``, which encodes one proposal at a time; the vectors agree to
the precision of the model's own batching.

**The nearest topics.** :func:`nearest_topics` ranks the topics for each thesis by cosine with
T22's :func:`~thematic_redundancy.redundancy.search.cosine_top_k`, best first; topics sorted by
their number (:func:`read_topics`) make an exact tie go to the lower topic id.

**The subfields of a program.** :func:`subfield_rows` counts, for each program, the subfield of
each thesis's rank-1 topic (the proposal the user reviews, U5; no threshold prunes it).

**The review sample.** :func:`review_sample` draws, for each program, ``per_program`` theses
uniformly without replacement with ``random.Random("<seed>:<program>")``, from the program's
doc codes in sorted order; the manual check of the Spanish-English match (R7) reads it from the
workbook of :func:`build_review_workbook`.

Tracked records hold aggregates only (D33): :func:`check_tracked` refuses any text that holds a
string of the snapshot or a doc code.
"""

import json
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from uuid import UUID

import numpy as np
import openpyxl
from openpyxl.worksheet.worksheet import Worksheet
from pydantic import BaseModel, ConfigDict

from thematic_redundancy.app.query import Proposal, ProposalEncoder, proposal_ficha
from thematic_redundancy.corpus.ficha import doc_code_for
from thematic_redundancy.gaps.results_store import check_privacy
from thematic_redundancy.labeling.objectives_check import (
    _add_list_validation,
    _save_atomically,
    _text_cell,
    _write_header,
)
from thematic_redundancy.redundancy.search import Neighbor, cosine_top_k
from thematic_redundancy.representation.build_chunks import chunk_fichas
from thematic_redundancy.representation.vectors import pool_chunk_vectors

__all__ = [
    "VERDICTS",
    "AssignmentRow",
    "OpenAlexTopic",
    "SubfieldRow",
    "TopicsError",
    "assign",
    "build_review_workbook",
    "check_tracked",
    "nearest_topics",
    "read_topics",
    "render_summary",
    "represent_topics",
    "review_sample",
    "save_workbook",
    "subfield_rows",
    "topic_proposal",
]

_NUMBER = re.compile(r"(\d+)$")
_TOPIC_NUMBER = re.compile(r"T(\d+)$")
BLOCK_TOPICS = 256
"""Topics encoded together: a block bounds the memory of the chunk vectors, and a block is one
progress line."""


class TopicsError(ValueError):
    """The OpenAlex Topics download cannot be assigned: a record lacks what the assignment
    needs, or the list is empty or repeats a topic. The message names the line, never its text."""


# --- Reading the topics -----------------------------------------------------------------------


@dataclass(frozen=True)
class OpenAlexTopic:
    """One OpenAlex topic, with the taxonomy above it (subfield, field and domain)."""

    topic_id: str
    number: int
    """The digits after the ``T`` of the id: topics are ordered by it, so a tie goes to the
    lower one."""
    name: str
    description: str
    subfield_id: str
    subfield_name: str
    field_name: str
    domain_name: str


def read_topics(content: bytes) -> tuple[OpenAlexTopic, ...]:
    """Return the topics of a ``topics.jsonl``, ordered by their numbers.

    Raises:
        TopicsError: if a line is not a JSON object, a topic lacks an id with a number, a name,
            a description or its subfield, field or domain with an id and a name, an id
            appears twice, or the download holds no topic.
    """
    topics: list[OpenAlexTopic] = []
    for line_number, line in enumerate(content.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            raise TopicsError(f"line {line_number} is not valid JSON") from None
        if not isinstance(record, dict):
            raise TopicsError(f"line {line_number} is not a JSON object")
        topics.append(_topic(record, line_number))
    if not topics:
        raise TopicsError("the download holds no topics")
    counts = Counter(topic.topic_id for topic in topics)
    repeated = sorted(identifier for identifier, times in counts.items() if times > 1)
    if repeated:
        raise TopicsError(f"topic {repeated[0]} appears twice")
    return tuple(sorted(topics, key=lambda topic: topic.number))


def _topic(record: Mapping[str, object], line: int) -> OpenAlexTopic:
    identifier = _text(record, "id", line)
    found = _TOPIC_NUMBER.search(identifier)
    if found is None:
        raise TopicsError(f"line {line}: the id has no topic number")
    subfield_id, subfield_name = _taxonomy(record, "subfield", line)
    _, field_name = _taxonomy(record, "field", line)
    _, domain_name = _taxonomy(record, "domain", line)
    return OpenAlexTopic(
        topic_id=identifier,
        number=int(found.group(1)),
        name=_text(record, "display_name", line),
        description=_text(record, "description", line),
        subfield_id=subfield_id,
        subfield_name=subfield_name,
        field_name=field_name,
        domain_name=domain_name,
    )


def _text(record: Mapping[str, object], key: str, line: int, label: str | None = None) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise TopicsError(f"line {line}: {label or key} is missing or blank")
    return value


def _taxonomy(record: Mapping[str, object], key: str, line: int) -> tuple[str, str]:
    """Return the id and the name of the ``key`` (subfield, field or domain) of a record."""
    value = record.get(key)
    if not isinstance(value, dict):
        raise TopicsError(f"line {line}: {key} is missing")
    return (
        _text(value, "id", line, f"{key}.id"),
        _text(value, "display_name", line, f"{key}.display_name"),
    )


# --- Representing a topic as the app represents a typed proposal -------------------------------


def topic_proposal(topic: OpenAlexTopic) -> Proposal:
    """Return the proposal a topic stands for: its name as the title, its description as the
    abstract and no objectives. Its keywords are not used."""
    return Proposal(title=topic.name, abstract=topic.description, objectives="")


def represent_topics(
    topics: Sequence[OpenAlexTopic],
    encoder: ProposalEncoder,
    *,
    block_size: int = BLOCK_TOPICS,
    report: Callable[[str], None],
) -> np.ndarray:
    """Return the ``section_mean`` vector of each topic, one row per topic in order, as
    :func:`~thematic_redundancy.app.query.represent` gives that of its proposal, with the topics
    encoded ``block_size`` at a time.

    Raises:
        ValueError: if ``block_size`` is below 1, or a topic gives no vector.
    """
    if block_size < 1:
        raise ValueError(f"block_size must be at least 1, not {block_size}")
    blocks = []
    for start in range(0, len(topics), block_size):
        block = topics[start : start + block_size]
        fichas = []
        for position, topic in enumerate(block, start=start + 1):
            identity = UUID(int=position)
            fichas.append(
                proposal_ficha(topic_proposal(topic)).model_copy(
                    update={"item_uuid": identity, "doc_code": doc_code_for(identity)}
                )
            )
        records = chunk_fichas(fichas, encoder.counter, encoder.max_tokens)
        pooled = pool_chunk_vectors(records, encoder.encoder.encode([r.text for r in records]))
        if pooled.doc_codes != tuple(ficha.doc_code for ficha in fichas):
            raise ValueError("a topic gave no chunk to represent it")
        blocks.append(pooled.section_mean)
        report(f"represented {start + len(block)} of {len(topics)} topics")
    return np.vstack(blocks)


# --- The nearest topics of each thesis ---------------------------------------------------------


def nearest_topics(
    thesis_vectors: np.ndarray, topic_vectors: np.ndarray, *, k: int
) -> tuple[tuple[Neighbor, ...], ...]:
    """Return, for each row of ``thesis_vectors``, its ``k`` most similar rows of
    ``topic_vectors`` by cosine, best first; an exact tie goes to the lower row.

    Raises:
        ValueError: if ``k`` is below 1 or above the number of topics, or a vector has no
            direction.
    """
    topic_count = len(topic_vectors)
    if not 1 <= k <= topic_count:
        raise ValueError(f"top_k must be between 1 and the {topic_count} topics, not {k}")
    return tuple(cosine_top_k(topic_vectors, row, k=k, exclude=None) for row in thesis_vectors)


class _Row(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


class AssignmentRow(_Row):
    """One row of the gitignored ``assignment.parquet``: one of a thesis's nearest topics."""

    doc_code: str
    program: str
    rank: int
    """1 for the nearest topic."""
    topic_id: str
    topic_name: str
    subfield_id: str
    subfield_name: str
    field_name: str
    domain_name: str
    cosine: float


def assign(
    doc_codes: Sequence[str],
    programs: Mapping[str, str],
    topics: Sequence[OpenAlexTopic],
    neighbors: Sequence[Sequence[Neighbor]],
) -> tuple[AssignmentRow, ...]:
    """Return the rows of each thesis's nearest topics, thesis by thesis, rank 1 first.

    ``neighbors`` holds, for each of ``doc_codes``, its nearest rows of ``topics``.

    Raises:
        ValueError: if ``neighbors`` does not hold one entry per thesis, or a thesis has no
            program.
    """
    if len(neighbors) != len(doc_codes):
        raise ValueError(f"{len(neighbors)} neighbor lists were given for {len(doc_codes)} theses")
    rows = []
    for doc_code, nearest in zip(doc_codes, neighbors, strict=True):
        program = programs.get(doc_code)
        if program is None:
            raise ValueError("a thesis of the document vectors has no program")
        for rank, neighbor in enumerate(nearest, start=1):
            topic = topics[neighbor.index]
            rows.append(
                AssignmentRow(
                    doc_code=doc_code,
                    program=program,
                    rank=rank,
                    topic_id=topic.topic_id,
                    topic_name=topic.name,
                    subfield_id=topic.subfield_id,
                    subfield_name=topic.subfield_name,
                    field_name=topic.field_name,
                    domain_name=topic.domain_name,
                    cosine=neighbor.score,
                )
            )
    return tuple(rows)


# --- The subfields of each program -------------------------------------------------------------


class SubfieldRow(_Row):
    """One row of the tracked ``subfields_by_program.parquet``: a subfield that holds at least
    one thesis's rank-1 topic of the program. Public taxonomy names and counts only (D33)."""

    program: str
    program_name: str
    subfield_id: str
    subfield_name: str
    field_name: str
    domain_name: str
    theses: int
    """The program's theses whose nearest topic is in the subfield."""
    program_theses: int
    share: float
    """:attr:`theses` over :attr:`program_theses`."""


def subfield_rows(
    assignments: Iterable[AssignmentRow], programs: Sequence[tuple[str, str]]
) -> tuple[SubfieldRow, ...]:
    """Return, for each program of ``programs`` (key and name, in order) that has theses, every
    subfield that holds at least one rank-1 topic of its theses, by thesis count descending then
    subfield number. No threshold prunes the list.

    Raises:
        ValueError: if a thesis's program is not one of ``programs``.
    """
    names = dict(programs)
    first: dict[tuple[str, str], AssignmentRow] = {}
    counts: Counter[tuple[str, str]] = Counter()
    totals: Counter[str] = Counter()
    for row in assignments:
        if row.rank != 1:
            continue
        if row.program not in names:
            raise ValueError(f"program '{row.program}' is not one of the configured programs")
        key = (row.program, row.subfield_id)
        first.setdefault(key, row)
        counts[key] += 1
        totals[row.program] += 1
    rows = []
    for program, name in programs:
        keys = sorted(
            (key for key in counts if key[0] == program),
            key=lambda key: (-counts[key], _number(key[1]), key[1]),
        )
        for key in keys:
            source = first[key]
            rows.append(
                SubfieldRow(
                    program=program,
                    program_name=name,
                    subfield_id=source.subfield_id,
                    subfield_name=source.subfield_name,
                    field_name=source.field_name,
                    domain_name=source.domain_name,
                    theses=counts[key],
                    program_theses=totals[program],
                    share=counts[key] / totals[program],
                )
            )
    return tuple(rows)


def _number(identifier: str) -> int:
    """Return the digits that end ``identifier``, or 0 when it has none."""
    found = _NUMBER.search(identifier)
    return int(found.group(1)) if found else 0


# --- The review sample -------------------------------------------------------------------------


def review_sample(
    assignments: Iterable[AssignmentRow],
    program_keys: Sequence[str],
    *,
    per_program: int,
    seed: int,
) -> tuple[AssignmentRow, ...]:
    """Return the rank-1 rows of the theses drawn for the manual check: for each program of
    ``program_keys``, in order, ``per_program`` theses (all of them when the program has fewer),
    uniformly without replacement with ``random.Random("<seed>:<program>")`` from the program's
    doc codes in sorted order, listed by doc code.

    Raises:
        ValueError: if ``per_program`` is below 1 or a thesis's program is not in
            ``program_keys``.
    """
    if per_program < 1:
        raise ValueError(f"per_program must be at least 1, not {per_program}")
    by_program: dict[str, dict[str, AssignmentRow]] = {key: {} for key in program_keys}
    for row in assignments:
        if row.rank != 1:
            continue
        if row.program not in by_program:
            raise ValueError(f"program '{row.program}' is not one of the configured programs")
        by_program[row.program][row.doc_code] = row
    drawn = []
    for program in program_keys:
        rows = by_program[program]
        codes = sorted(rows)
        chosen = random.Random(f"{seed}:{program}").sample(codes, min(per_program, len(codes)))
        drawn += [rows[code] for code in sorted(chosen)]
    return tuple(drawn)


# --- The workbook of the manual check ----------------------------------------------------------

VERDICTS = ("Sí", "No", "Dudoso")
"""The answers of the ``¿Pertinente?`` column: the assigned topic fits the thesis, does not, or
the reviewer is unsure."""
REVIEW_SHEET = "Revisión"
GUIDE_SHEET = "Instrucciones"
REVIEW_COLUMNS = (
    "Código de la tesis",
    "Carrera",
    "Título de la tesis",
    "Tema de OpenAlex asignado",
    "Subcampo",
    "Coseno",
    "¿Pertinente?",
)
REVIEW_WIDTHS = (16, 26, 60, 44, 30, 10, 14)
GUIDE_LINES = (
    "Revisión del cruce entre las tesis y los temas de OpenAlex",
    "",
    "Cada fila es una tesis con el tema de OpenAlex más cercano que le asignó el sistema.",
    "Los títulos de las tesis están en español y los temas de OpenAlex, en inglés: esta "
    "revisión comprueba que la comparación entre idiomas funciona.",
    "En la columna «¿Pertinente?» elija Sí si el tema describe razonablemente el asunto de la "
    "tesis, No si no lo describe, o Dudoso si no puede decidirlo.",
    "El coseno es la cercanía entre la tesis y el tema; no es un porcentaje.",
    "Este archivo no se sube a git: contiene títulos de tesis.",
)


def build_review_workbook(
    rows: Sequence[AssignmentRow],
    titles: Mapping[str, str],
    program_names: Mapping[str, str],
) -> openpyxl.Workbook:
    """Return the workbook of the manual check: a guide and one row per drawn thesis, with its
    title, its program, its nearest topic, the topic's subfield, the cosine, and an empty
    drop-down column for the verdict (:data:`VERDICTS`). Text in Spanish.

    Raises:
        ValueError: if a drawn thesis has no title or its program has no name.
    """
    workbook = openpyxl.Workbook()
    review = workbook.active
    assert review is not None
    review.title = REVIEW_SHEET
    _write_header(review, REVIEW_COLUMNS, REVIEW_WIDTHS)
    for number, row in enumerate(rows, start=2):
        if row.doc_code not in titles:
            raise ValueError("a drawn thesis has no title")
        if row.program not in program_names:
            raise ValueError(f"program '{row.program}' has no name")
        values = (
            row.doc_code,
            program_names[row.program],
            titles[row.doc_code],
            row.topic_name,
            row.subfield_name,
            round(row.cosine, 4),
        )
        for column, value in enumerate(values, start=1):
            _text_cell(review, number, column, value)
    review.freeze_panes = "A2"
    _add_list_validation(review, len(REVIEW_COLUMNS), VERDICTS, 2, max(len(rows) + 1, 2))
    guide: Worksheet = workbook.create_sheet(GUIDE_SHEET)
    guide.column_dimensions["A"].width = 110
    for number, line in enumerate(GUIDE_LINES, start=1):
        _text_cell(guide, number, 1, line)
    return workbook


save_workbook = _save_atomically
"""Save a workbook beside its path and move it into place, so it appears whole or not at all."""


# --- The summary and the privacy check of the tracked records ---------------------------------


def render_summary(
    rows: Sequence[SubfieldRow],
    *,
    snapshot_id: str,
    download_id: str,
    winner: str,
    representation: str,
    provisional: bool,
    topics: int,
    theses: int,
    top_k: int,
) -> str:
    """Return ``summary.md``: for each program, the subfields of its theses's nearest topics
    with the thesis counts. Public taxonomy names and counts only."""
    lines = [
        f"# OpenAlex subfields of the programs, snapshot {snapshot_id}",
        "",
        f"Each of the {theses} theses is placed on its nearest of the {topics} OpenAlex topics of "
        f"download `{download_id}` (the {top_k} nearest are kept in the gitignored data), by the "
        f"cosine of its document vector with the topic's vector. Both come from the winner "
        f"{winner} ({representation}): a topic is represented as the app's query view "
        "represents a typed proposal, its name as the title and its description as the abstract.",
        "",
        "This is the proposal that the user reviews (U5): a subfield is listed when at least one "
        "thesis of the program has its rank-1 topic in it, and no threshold prunes the list. "
        "Which theses fall in each subfield is in the gitignored `data/processed/` only.",
    ]
    if provisional:
        lines += [
            "",
            "The winner is provisional until T22 closes stage 2 of the selection (D30 E3); if it "
            "changes, the assignment is made again by the same rules.",
        ]
    programs = list(dict.fromkeys(row.program for row in rows))
    for program in programs:
        mine = [row for row in rows if row.program == program]
        lines += [
            "",
            f"## {mine[0].program_name} (`{program}`)",
            "",
            f"{mine[0].program_theses} theses in {len(mine)} subfields.",
            "",
            "| Subfield | Field | Domain | Theses | Share |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {row.subfield_name} | {row.field_name} | {row.domain_name} | {row.theses} | "
            f"{row.share:.1%} |"
            for row in mine
        ]
    return "\n".join(lines)


def check_tracked(
    contents: Mapping[str, str], sensitive: frozenset[str], doc_codes: Iterable[str]
) -> None:
    """Refuse ``contents``, texts by file name, if any holds a string of ``sensitive`` (titles,
    abstracts, names, ORCID iDs) or one of ``doc_codes``.

    Raises:
        PrivacyError: naming each file and how many strings it holds, never the strings.
    """
    check_privacy(contents, sensitive | frozenset(doc_codes))
