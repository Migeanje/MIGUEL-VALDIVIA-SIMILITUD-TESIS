"""Assign each thesis to its nearest OpenAlex topics, offline (T25, D17, U5, R7)::

    uv run python -m thematic_redundancy.reference.openalex_assign [--project-root PATH]
        [--snapshot-id ID] [--download-id ID]

The command reads the OpenAlex Topics download of :mod:`.openalex_topics`
(``<paths.data_dir>/raw/openalex/topics/<download_id>/topics.jsonl``) and checks it against its
tracked manifest: the file's SHA-256 and its record count must be the ones recorded. It places
every thesis of the snapshot on its nearest topics by the cosine of the winner's document
vectors with the topic's vector, and writes the proposal that the user reviews (U5) and a sample
for the manual check of the Spanish-English match (R7). It sends nothing over the network.

**One representation.** The winner and its document vectors are read as the app's query view
reads them (:func:`~thematic_redundancy.app.query.load_query_index`: T19's records, the
embeddings and the chunk manifest, each checked against its manifest), and the model and the
tokenizers load from the local Hugging Face cache only, as
:func:`~thematic_redundancy.app.query.load_proposal_encoder` loads them. Each topic is
represented exactly as a typed proposal is (:mod:`.topic_assignment`): its name as the title,
its description as the abstract, no objectives; its keywords are not used. The winner is
provisional until T22 confirms it (D30 E3), and the manifest says so.

**Outputs** (``<snapshot_id>`` is the snapshot):

- ``<paths.data_dir>/processed/<snapshot_id>/openalex/``, gitignored: ``assignment.parquet``
  (each thesis's nearest topics with their subfield, field and domain) and
  ``revision_temas_openalex.xlsx``, the workbook for the manual check, in Spanish, with the
  titles of the sampled theses;
- ``<paths.results_dir>/reference/openalex/assignment/<snapshot_id>/``, tracked by git:
  ``subfields_by_program.parquet`` (for each program, every subfield that holds a thesis's
  rank-1 topic, with the counts), ``summary.md`` and ``manifest.json``, written last. Aggregates
  and public taxonomy names only (D33): every tracked text passes the privacy guard before any
  file is written, and a thesis title, abstract, sentence, person name, ORCID iD or doc code
  refuses the run.

**How a run behaves.** It holds the run lock of the tracked folder. An assignment is never
overwritten: a run is refused when the manifest exists, or when the workbook does (it may hold
the user's verdicts); to assign again, move the earlier records away first. A dirty git tree is
recorded in the manifest, not refused. Progress goes to stderr and a summary without thesis text
to stdout; the exit code is 0 on success, 1 after an error and 130 after an interruption.
"""

import argparse
import hashlib
import platform
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict

from thematic_redundancy.app.data import (
    AppSettings,
    ArtifactError,
    load_experiment,
    load_gaps,
    load_theses,
    load_topic_map,
    locate_sources,
)
from thematic_redundancy.app.query import (
    LoadCounter,
    LoadEncoder,
    ModelError,
    load_proposal_encoder,
    load_query_index,
)
from thematic_redundancy.corpus.build_fichas import FICHAS_MANIFEST_FILE_NAME
from thematic_redundancy.corpus.profile import sensitive_strings
from thematic_redundancy.corpus.snapshot import (
    METADATA_FILE_NAME,
    RAW_DIR_NAME,
    check_snapshot_id,
    latest_snapshot_id,
    read_snapshot,
)
from thematic_redundancy.reference.openalex_topics import (
    MANIFEST_FILE_NAME as TOPICS_MANIFEST_FILE_NAME,
)
from thematic_redundancy.reference.openalex_topics import (
    OPENALEX_DIR_NAME,
    REFERENCE_DIR_NAME,
    TOPICS_DIR_NAME,
    TOPICS_FILE_NAME,
    TopicsManifest,
    check_download_id,
)
from thematic_redundancy.reference.topic_assignment import (
    AssignmentRow,
    OpenAlexTopic,
    SubfieldRow,
    assign,
    build_review_workbook,
    check_tracked,
    nearest_topics,
    read_topics,
    render_summary,
    represent_topics,
    review_sample,
    save_workbook,
    subfield_rows,
)
from thematic_redundancy.representation.build_chunks import CHUNKS_MANIFEST_FILE_NAME
from thematic_redundancy.representation.build_embeddings import (
    EMBEDDINGS_DIR_NAME,
    EMBEDDINGS_MANIFEST_FILE_NAME,
)
from thematic_redundancy.shared.config import AppConfig, load_config
from thematic_redundancy.shared.filesystem import exclusive_run, write_text_atomically
from thematic_redundancy.shared.storage import ParquetTableStore
from thematic_redundancy.topic_map.run_experiment import GitState, read_git_state

CONFIG_PATH = Path("config") / "default.yaml"
RUN_COMMAND = "uv run python -m thematic_redundancy.reference.openalex_assign"
PROCESSED_DIR_NAME = "processed"
ASSIGNMENT_DIR_NAME = "assignment"
ASSIGNMENT_FILE_NAME = "assignment.parquet"
WORKBOOK_FILE_NAME = "revision_temas_openalex.xlsx"
SUBFIELDS_FILE_NAME = "subfields_by_program.parquet"
SUMMARY_FILE_NAME = "summary.md"
MANIFEST_FILE_NAME = "manifest.json"

LIBRARIES = ("numpy", "openpyxl", "pyarrow", "pydantic", "sentence-transformers", "torch")
"""The libraries the records depend on: the vectors, the tables, the workbook and the model."""

MAPPING = {
    "topic_title": "display_name",
    "topic_abstract": "description",
    "topic_objectives": "empty",
    "topic_keywords": "not used",
    "nearest": "cosine of the document vector with the topic's vector, an exact tie to the "
    "lower topic number",
    "sample": 'random.Random("<seed>:<program>"), uniform without replacement from the '
    "program's sorted doc codes",
}
"""How the topics are represented and the sample is drawn, as the manifest records it."""


class AssignmentError(ValueError):
    """The assignment cannot go on: the download disagrees with its manifest, an input is
    missing, or another run holds the lock."""


class AssignmentExistsError(FileExistsError):
    """An assignment of this snapshot already exists; assignments are never overwritten."""


class _ManifestModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


class AssignmentManifest(_ManifestModel):
    """Provenance and summary of one assignment, saved as ``manifest.json``: no thesis text."""

    snapshot_id: str
    download_id: str
    winner: str
    """T19's winning configuration (D30), such as ``C4``."""
    representation: str
    """The model that embedded the theses and the topics."""
    model_revision: str
    provisional: bool
    """Whether the winner still waits for T22's labeled-set F1 (stage 2 of D30 E3)."""
    settings: dict[str, int]
    """The values of the ``openalex_assignment`` block."""
    mapping: dict[str, str]
    """How a topic is represented and how the sample is drawn (:data:`MAPPING`)."""
    config_sha256: str
    git_commit: str
    git_dirty: tuple[str, ...]
    """Changed or untracked paths of the code when the assignment ran."""
    counts: dict[str, int]
    inputs: dict[str, str]
    """SHA-256 of every input, by name."""
    files: dict[str, str]
    """SHA-256 of each tracked file written beside the manifest, by name."""
    data_files: dict[str, str]
    """SHA-256 of each gitignored file written, by name."""
    versions: dict[str, str]
    started_at: datetime
    finished_at: datetime
    seconds: float
    represent_seconds: float
    """Time that the topics took to represent, the model's load excluded."""


@dataclass(frozen=True)
class Places:
    """Where one assignment goes; every path is absolute."""

    results_dir: Path
    results_relative: str
    """``results_dir`` relative to the project root, with ``/``, as git names it."""
    processed_dir: Path

    @property
    def manifest_file(self) -> Path:
        return self.results_dir / MANIFEST_FILE_NAME

    @property
    def assignment_file(self) -> Path:
        return self.processed_dir / ASSIGNMENT_FILE_NAME

    @property
    def workbook_file(self) -> Path:
        return self.processed_dir / WORKBOOK_FILE_NAME


def assignment_places(config: AppConfig, project_root: Path, snapshot_id: str) -> Places:
    """Return the folders of the assignment of ``snapshot_id`` under the configured
    directories."""
    root = Path(project_root).resolve()
    paths = config.paths.resolve_against(root)
    results = paths.results_dir / REFERENCE_DIR_NAME / OPENALEX_DIR_NAME / ASSIGNMENT_DIR_NAME
    results = results / snapshot_id
    return Places(
        results_dir=results,
        results_relative=results.relative_to(root).as_posix(),
        processed_dir=paths.data_dir / PROCESSED_DIR_NAME / snapshot_id / OPENALEX_DIR_NAME,
    )


def require_new_assignment(places: Places, snapshot_id: str) -> None:
    """Raise :class:`AssignmentExistsError` when the manifest or the workbook exists."""
    for path in (places.manifest_file, places.workbook_file):
        if path.exists() or path.is_symlink():
            raise AssignmentExistsError(
                f"the assignment of snapshot {snapshot_id} already exists: {path} is there; "
                "assignments are never overwritten (the workbook may hold verdicts), so move "
                "the earlier records away to assign again"
            )


# --- The download -----------------------------------------------------------------------------


def latest_download_id(results_topics: Path) -> str:
    """Return the id of the download whose manifest records the latest retrieval time.

    Raises:
        FileNotFoundError: if there is no download.
        ValueError: if a manifest is damaged.
    """
    found = []
    if results_topics.is_dir():
        for path in results_topics.iterdir():
            manifest = path / TOPICS_MANIFEST_FILE_NAME
            if path.is_dir() and manifest.is_file():
                try:
                    check_download_id(path.name)
                except ValueError:
                    continue
                recorded = TopicsManifest.model_validate_json(manifest.read_bytes())
                found.append((recorded.retrieved_at, path.name))
    if not found:
        raise FileNotFoundError(
            f"no OpenAlex Topics download under {results_topics}; run "
            "thematic_redundancy.reference.openalex_topics first"
        )
    return max(found)[1]


@dataclass(frozen=True)
class TopicsDownload:
    """The topics of one download, once the file matched its manifest."""

    download_id: str
    topics: tuple[OpenAlexTopic, ...]
    input_sha256: dict[str, str]


def read_download(config: AppConfig, project_root: Path, download_id: str) -> TopicsDownload:
    """Read the download ``download_id`` and check it against its tracked manifest.

    Raises:
        FileNotFoundError: if the manifest or the data file is missing.
        AssignmentError: if the file's SHA-256 or its record count differs from the manifest's,
            or the manifest is of another download.
        TopicsError: if a topic cannot be assigned.
        ValueError: if the manifest is damaged.
    """
    root = Path(project_root).resolve()
    paths = config.paths.resolve_against(root)
    data_file = (
        paths.data_dir / RAW_DIR_NAME / OPENALEX_DIR_NAME / TOPICS_DIR_NAME / download_id
    ) / TOPICS_FILE_NAME
    manifest_file = (
        paths.results_dir / REFERENCE_DIR_NAME / OPENALEX_DIR_NAME / TOPICS_DIR_NAME / download_id
    ) / TOPICS_MANIFEST_FILE_NAME
    manifest_bytes = manifest_file.read_bytes()
    manifest = TopicsManifest.model_validate_json(manifest_bytes)
    if manifest.download_id != download_id:
        raise AssignmentError(
            f"the manifest of download {download_id} is of {manifest.download_id}"
        )
    recorded = manifest.data_files.get(TOPICS_FILE_NAME)
    if recorded is None:
        raise AssignmentError(
            f"the manifest of download {download_id} records no {TOPICS_FILE_NAME}"
        )
    content = data_file.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != recorded.sha256 or len(content) != recorded.size_bytes:
        raise AssignmentError(
            f"{TOPICS_FILE_NAME} of download {download_id} differs from the SHA-256 that its "
            "manifest records, so it is not used"
        )
    topics = read_topics(content)
    if len(topics) != manifest.records_written:
        raise AssignmentError(
            f"the manifest of download {download_id} records {manifest.records_written} records, "
            f"but {TOPICS_FILE_NAME} holds {len(topics)}"
        )
    return TopicsDownload(
        download_id=download_id,
        topics=topics,
        input_sha256={
            TOPICS_FILE_NAME: digest,
            "topics_manifest.json": hashlib.sha256(manifest_bytes).hexdigest(),
        },
    )


# --- The snapshot's strings -------------------------------------------------------------------


@dataclass(frozen=True)
class PrivacyInputs:
    """What the privacy guard reads: the snapshot's strings that no tracked output may hold."""

    sensitive: frozenset[str]
    input_sha256: dict[str, str]
    """The SHA-256 of the file the strings came from, by name."""


def load_privacy_inputs(config: AppConfig, project_root: Path, snapshot_id: str) -> PrivacyInputs:
    """Return the snapshot's sensitive strings (``corpus/profile.py``).

    Raises:
        FileNotFoundError: if the snapshot is missing.
        ValueError: if it is damaged.
    """
    data_dir = config.paths.resolve_against(project_root).data_dir
    snapshot, records = read_snapshot(data_dir / RAW_DIR_NAME / snapshot_id)
    return PrivacyInputs(
        sensitive=sensitive_strings(records),
        input_sha256={METADATA_FILE_NAME: snapshot.metadata_sha256},
    )


# --- The run ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Assignment:
    """Everything a run computed, ready to write."""

    snapshot_id: str
    download_id: str
    winner: str
    representation: str
    revision: str
    provisional: bool
    doc_codes: tuple[str, ...]
    topics: int
    rows: tuple[AssignmentRow, ...]
    subfields: tuple[SubfieldRow, ...]
    sample: tuple[AssignmentRow, ...]
    titles: dict[str, str]
    program_names: dict[str, str]
    represent_seconds: float
    inputs: dict[str, str]


def compute(
    config: AppConfig,
    project_root: Path,
    snapshot_id: str,
    download: TopicsDownload,
    *,
    load_encoder: LoadEncoder | None,
    load_counter: LoadCounter | None,
    timer: Callable[[], float],
    report: Callable[[str], None],
) -> Assignment:
    """Read the winner's records as the app does, represent the topics and place the theses.

    Raises:
        ArtifactError: if a saved artifact is missing, changed or inconsistent.
        ModelError: if the model or a tokenizer is not in the local cache or is not the corpus's.
        AssignmentError: if the configuration or the records disagree.
        ValueError: if a vector has no direction.
    """
    settings = config.openalex_assignment
    topics = download.topics
    if settings.top_k > len(topics):
        raise AssignmentError(
            f"top_k ({settings.top_k}) is more than the {len(topics)} topics of the download"
        )
    report("reading the winner's records as the app's query view does")
    sources = locate_sources(AppSettings(project_root, snapshot_id))
    experiment = load_experiment(sources)
    theses = load_theses(sources, experiment)
    topic_map = load_topic_map(sources, experiment, theses)
    index = load_query_index(sources, experiment, topic_map, load_gaps(sources, experiment, theses))
    programs = dict(zip(theses["doc_code"], theses["program"], strict=True))
    titles = dict(zip(theses["doc_code"], theses["title"], strict=True))
    report(f"loading {index.model_id} from the local cache")
    encoder = load_proposal_encoder(
        sources, index, load_encoder=load_encoder, load_counter=load_counter
    )
    report(f"representing {len(topics)} topics")
    started = timer()
    topic_vectors = represent_topics(topics, encoder, report=report)
    represent_seconds = timer() - started
    report(f"placing {len(index.doc_codes)} theses")
    neighbors = nearest_topics(
        np.asarray(index.vectors, dtype=np.float64), topic_vectors, k=settings.top_k
    )
    rows = assign(index.doc_codes, programs, topics, neighbors)
    configured = [(program.key, program.name) for program in config.snapshot.programs]
    interim = sources.fichas_dir
    return Assignment(
        snapshot_id=snapshot_id,
        download_id=download.download_id,
        winner=experiment.winner.configuration,
        representation=index.model_id,
        revision=index.revision,
        provisional=experiment.provisional,
        doc_codes=index.doc_codes,
        topics=len(topics),
        rows=rows,
        subfields=subfield_rows(rows, configured),
        sample=review_sample(
            rows,
            [key for key, _ in configured],
            per_program=settings.review_sample_per_program,
            seed=settings.seed,
        ),
        titles=titles,
        program_names=dict(configured),
        represent_seconds=max(represent_seconds, 0.0),
        inputs={
            **download.input_sha256,
            "embeddings_manifest.json": _sha256(
                interim / EMBEDDINGS_DIR_NAME / EMBEDDINGS_MANIFEST_FILE_NAME
            ),
            "chunks_manifest.json": _sha256(interim / CHUNKS_MANIFEST_FILE_NAME),
            "fichas_manifest.json": _sha256(interim / FICHAS_MANIFEST_FILE_NAME),
            "t19_manifest.json": experiment.manifest_sha256,
            CONFIG_PATH.name: _sha256(project_root / CONFIG_PATH),
        },
    )


def tracked_summary(result: Assignment, config: AppConfig) -> str:
    """Return ``summary.md`` for ``result``."""
    return render_summary(
        result.subfields,
        snapshot_id=result.snapshot_id,
        download_id=result.download_id,
        winner=result.winner,
        representation=result.representation,
        provisional=result.provisional,
        topics=result.topics,
        theses=len(result.doc_codes),
        top_k=config.openalex_assignment.top_k,
    )


def tracked_texts(result: Assignment, summary: str) -> dict[str, str]:
    """Return the text of each tracked output but the manifest, by file name: the table as the
    JSON of its rows, one per line."""
    return {
        SUBFIELDS_FILE_NAME: "\n".join(row.model_dump_json() for row in result.subfields),
        SUMMARY_FILE_NAME: summary,
    }


def write_outputs(
    places: Places,
    result: Assignment,
    config: AppConfig,
    *,
    privacy: PrivacyInputs,
    manifest: Callable[[dict[str, str], dict[str, str]], AssignmentManifest],
) -> AssignmentManifest:
    """Write the records once every tracked output passes the privacy guard: the gitignored
    assignment, the tracked table and summary, the workbook, then ``manifest.json`` last.

    ``manifest`` builds the manifest from the SHA-256 of the tracked and the gitignored files.

    Raises:
        PrivacyError: if a tracked text holds a string of the snapshot or a doc code; nothing
            is written then.
        OSError: if writing fails; the earlier manifest, if any, then stays.
    """
    summary = tracked_summary(result, config).rstrip("\n")
    texts = tracked_texts(result, summary)
    sensitive = privacy.sensitive
    check_tracked(
        {**texts, MANIFEST_FILE_NAME: manifest({}, {}).model_dump_json(indent=2)},
        sensitive,
        result.doc_codes,
    )
    store = ParquetTableStore()
    places.processed_dir.mkdir(parents=True, exist_ok=True)
    places.results_dir.mkdir(parents=True, exist_ok=True)
    store.write(result.rows, places.assignment_file, model_cls=AssignmentRow)
    store.write(result.subfields, places.results_dir / SUBFIELDS_FILE_NAME, model_cls=SubfieldRow)
    write_text_atomically(places.results_dir / SUMMARY_FILE_NAME, summary)
    save_workbook(
        build_review_workbook(result.sample, result.titles, result.program_names),
        places.workbook_file,
    )
    final = manifest(
        {
            name: _sha256(places.results_dir / name)
            for name in (SUBFIELDS_FILE_NAME, SUMMARY_FILE_NAME)
        },
        {
            name: _sha256(places.processed_dir / name)
            for name in (ASSIGNMENT_FILE_NAME, WORKBOOK_FILE_NAME)
        },
    )
    text = final.model_dump_json(indent=2)
    check_tracked({MANIFEST_FILE_NAME: text}, sensitive, result.doc_codes)
    # The commit point: until it is written, the folder holds no manifest.
    write_text_atomically(places.manifest_file, text)
    return final


def library_versions() -> dict[str, str]:
    """Return the versions of Python and of the libraries the records depend on."""
    return {"python": platform.python_version(), **{name: version(name) for name in LIBRARIES}}


def describe(manifest: AssignmentManifest, places: Places, result: Assignment) -> str:
    """Describe the run in counts and places, without thesis text."""
    counts = manifest.counts
    tree = (
        "clean"
        if not manifest.git_dirty
        else f"{len(manifest.git_dirty)} changed path{'s' if len(manifest.git_dirty) > 1 else ''} "
        "(recorded in the manifest)"
    )
    per_program = {}
    for row in result.subfields:
        per_program[row.program_name] = per_program.get(row.program_name, 0) + 1
    return "\n".join(
        [
            f"OpenAlex assignment of snapshot {manifest.snapshot_id}, download "
            f"{manifest.download_id}",
            f"Winner {manifest.winner}"
            + (" (provisional)" if manifest.provisional else "")
            + f": {manifest.representation}, revision {manifest.model_revision}",
            f"{counts['theses']} theses on {counts['topics']} topics, top "
            f"{manifest.settings['top_k']} kept: {counts['assignment_rows']} assignments, "
            f"{counts['subfield_rows']} program and subfield rows",
            *(f"  {name}: {number} subfields" for name, number in per_program.items()),
            f"Review sample: {counts['review_sample']} theses in {places.workbook_file}",
            f"Tracked: {places.results_dir}, {MANIFEST_FILE_NAME} last",
            f"Data: {places.processed_dir}",
            f"Git: commit {manifest.git_commit}, {tree}",
            f"Seconds: {manifest.seconds:.1f} (topics {manifest.represent_seconds:.1f})",
        ]
    )


# --- The command ------------------------------------------------------------------------------


def _parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m thematic_redundancy.reference.openalex_assign",
        description=(
            "Assign every thesis of a snapshot to its nearest OpenAlex topics, offline (T25). "
            "The topics of the download (checked against its tracked manifest) are represented "
            "as the app represents a typed proposal, with the winner's model from the local "
            "cache, and each thesis keeps its nearest topics by cosine. It writes the subfields "
            "of each program (the proposal for the user's review) and a summary under "
            "results/reference/openalex/assignment/<snapshot>/ (tracked by git, aggregates "
            "only), and the assignment and the review workbook under "
            "data/processed/<snapshot>/openalex/ (gitignored). The winner is provisional until "
            "T22 confirms it. An existing assignment is never overwritten."
        ),
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(),
        help=f"project root that holds {CONFIG_PATH.as_posix()} (default: current directory)",
    )
    parser.add_argument("--snapshot-id", help="snapshot to use (default: the harvested last)")
    parser.add_argument(
        "--download-id",
        help="OpenAlex Topics download to use (default: the one retrieved last)",
    )
    return parser.parse_args(argv)


def _progress(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def _now() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


def main(
    argv: Sequence[str] | None = None,
    *,
    load_encoder: LoadEncoder | None = None,
    load_counter: LoadCounter | None = None,
    load_privacy: Callable[[AppConfig, Path, str], PrivacyInputs] = load_privacy_inputs,
    git: Callable[[Path, str], GitState] = read_git_state,
    clock: Callable[[], datetime] = _now,
    timer: Callable[[], float] = time.perf_counter,
) -> int:
    """Run the command line and return its exit code: 0 on success, 1 after an error, and 130
    after an interruption. ``load_encoder`` and ``load_counter`` replace the model and the
    tokenizers, ``load_privacy`` the snapshot's strings, and the other arguments git and the
    clocks, in tests."""
    arguments = _parse_arguments(argv)
    root = arguments.project_root.resolve()
    try:
        config = load_config(root / CONFIG_PATH)
        paths = config.paths.resolve_against(root)
        snapshot_id = check_snapshot_id(
            arguments.snapshot_id or latest_snapshot_id(paths.data_dir / RAW_DIR_NAME)
        )
        places = assignment_places(config, root, snapshot_id)
        require_new_assignment(places, snapshot_id)
        topics_results = (
            paths.results_dir / REFERENCE_DIR_NAME / OPENALEX_DIR_NAME / TOPICS_DIR_NAME
        )
        download_id = check_download_id(arguments.download_id or latest_download_id(topics_results))
        download = read_download(config, root, download_id)
        state = git(root, places.results_relative)
        places.results_dir.mkdir(parents=True, exist_ok=True)
        busy = AssignmentError(
            f"another assignment holds the lock of {places.results_relative}; let it finish first"
        )
        with exclusive_run(places.results_dir, busy):
            require_new_assignment(places, snapshot_id)
            started_at, started = clock(), timer()
            privacy = load_privacy(config, root, snapshot_id)
            result = compute(
                config,
                root,
                snapshot_id,
                download,
                load_encoder=load_encoder,
                load_counter=load_counter,
                timer=timer,
                report=_progress,
            )
            _progress(f"writing the records, {MANIFEST_FILE_NAME} last")
            finished_at, seconds = clock(), timer() - started
            written = write_outputs(
                places,
                result,
                config,
                privacy=privacy,
                manifest=lambda files, data_files: _manifest(
                    result,
                    config,
                    state,
                    inputs={**result.inputs, **privacy.input_sha256},
                    files=files,
                    data_files=data_files,
                    started_at=started_at,
                    finished_at=finished_at,
                    seconds=seconds,
                ),
            )
    except KeyboardInterrupt:
        print(
            f"interrupted: records that differ from {MANIFEST_FILE_NAME} are stale, and a "
            "workbook already written must be moved away before the command is run again",
            file=sys.stderr,
        )
        return 130
    except (
        OSError,
        ValueError,
        ArtifactError,
        ModelError,
        yaml.YAMLError,
    ) as error:
        print(f"error: {' '.join(str(error).split())}", file=sys.stderr)
        return 1
    print(describe(written, places, result))
    return 0


def _manifest(
    result: Assignment,
    config: AppConfig,
    state: GitState,
    *,
    inputs: Mapping[str, str],
    files: Mapping[str, str],
    data_files: Mapping[str, str],
    started_at: datetime,
    finished_at: datetime,
    seconds: float,
) -> AssignmentManifest:
    settings = config.openalex_assignment
    programs = {row.program for row in result.rows}
    return AssignmentManifest(
        snapshot_id=result.snapshot_id,
        download_id=result.download_id,
        winner=result.winner,
        representation=result.representation,
        model_revision=result.revision,
        provisional=result.provisional,
        settings=settings.model_dump(),
        mapping=dict(MAPPING),
        config_sha256=inputs[CONFIG_PATH.name],
        git_commit=state.commit,
        git_dirty=state.dirty,
        counts={
            "theses": len(result.doc_codes),
            "topics": result.topics,
            "programs": len(programs),
            "assignment_rows": len(result.rows),
            "subfield_rows": len(result.subfields),
            "review_sample": len(result.sample),
        },
        inputs=dict(inputs),
        files=dict(files),
        data_files=dict(data_files),
        versions=library_versions(),
        started_at=started_at,
        finished_at=finished_at,
        seconds=round(max(seconds, 0.0), 3),
        represent_seconds=round(result.represent_seconds, 3),
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
