"""The command that assigns each thesis to its nearest OpenAlex topics (T25, second slice, D17,
U5, R7): what it reads and checks, what it writes and where, what it refuses, and its exit codes.

Every test runs the command on the app's synthetic project (snapshot ``S1``) with the stand-in
encoder and tokenizers, a fake download of four invented topics, and no network."""

import hashlib
import json
import shutil
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pytest
from assignment_fakes import (
    CONFIG,
    DOWNLOAD_ID,
    THESES,
    FakeEncoder,
    Project,
    load_fake_counter,
    load_fake_encoder,
    make_project,
    proposal_encoder,
    synthetic_topics,
    thesis_vector,
    topic_record,
    write_download,
)
from assignment_fakes import SNAPSHOT as SNAPSHOT_ID
from assignment_fakes import WINNER_MODEL as WINNER

from thematic_redundancy.app.query import represent
from thematic_redundancy.reference import openalex_assign
from thematic_redundancy.reference.openalex_assign import PrivacyInputs, main
from thematic_redundancy.reference.openalex_topics import TopicsManifest
from thematic_redundancy.reference.topic_assignment import (
    AssignmentRow,
    SubfieldRow,
    read_topics,
    topic_proposal,
)
from thematic_redundancy.shared.filesystem import exclusive_run
from thematic_redundancy.shared.storage import ParquetTableStore
from thematic_redundancy.topic_map.run_experiment import GitState

CLEAN = GitState(commit="c" * 40, dirty=())
FIXED_START = datetime(2026, 12, 11, 15, 0, 0, tzinfo=UTC)


class Run:
    """One run of the command: its exit code and what it printed."""

    def __init__(self, code: int, out: str, err: str) -> None:
        self.code, self.out, self.err = code, out, err


@pytest.fixture
def project(tmp_path: Path) -> Project:
    project = make_project(tmp_path / "project")
    write_download(project.root, synthetic_topics())
    return project


def run(
    project: Project,
    capsys: pytest.CaptureFixture[str],
    *arguments: str,
    sensitive: frozenset[str] = frozenset(),
    git: Callable[[Path, str], GitState] = lambda root, relative: CLEAN,
    load_encoder: Callable[..., Any] = load_fake_encoder,
) -> Run:
    ticks = iter(range(0, 1000, 2))
    moments = iter(FIXED_START + timedelta(seconds=n) for n in range(100))
    code = main(
        ["--project-root", str(project.root), "--snapshot-id", SNAPSHOT_ID, *arguments],
        load_encoder=load_encoder,
        load_counter=load_fake_counter,
        load_privacy=lambda config, root, snapshot: PrivacyInputs(
            sensitive, {"metadata.jsonl": "m" * 64}
        ),
        git=git,
        clock=lambda: next(moments),
        timer=lambda: float(next(ticks)),
    )
    captured = capsys.readouterr()
    return Run(code, captured.out, captured.err)


def processed(project: Project) -> Path:
    return project.root / "data" / "processed" / SNAPSHOT_ID / "openalex"


def tracked(project: Project) -> Path:
    return project.root / "results" / "reference" / "openalex" / "assignment" / SNAPSHOT_ID


def files_of(directory: Path) -> dict[str, bytes]:
    if not directory.exists():
        return {}
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != ".lock"
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def set_config(project: Project, old: str, new: str) -> None:
    path = project.root / "config" / "default.yaml"
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")


def expected_ranking() -> dict[str, list[tuple[int, float]]]:
    """Each thesis's topics, best first, from the cosines worked out apart from the command:
    the topics as the app represents a proposal, the theses' document vectors."""
    topics = read_topics(
        "".join(json.dumps(record) + "\n" for record in synthetic_topics()).encode()
    )
    encoder = proposal_encoder()
    vectors = np.stack([represent(topic_proposal(topic), encoder) for topic in topics])
    units = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    ranking = {}
    for thesis in THESES:
        vector = thesis_vector(thesis).astype(np.float32).astype(np.float64)
        scores = units @ (vector / np.linalg.norm(vector))
        order = sorted(range(len(topics)), key=lambda row: (-scores[row], topics[row].number))
        ranking[thesis.doc_code] = [(topics[row].number, float(scores[row])) for row in order]
    return ranking


def read_assignment(project: Project) -> tuple[AssignmentRow, ...]:
    return ParquetTableStore().read(AssignmentRow, processed(project) / "assignment.parquet")


def read_subfields(project: Project) -> tuple[SubfieldRow, ...]:
    return ParquetTableStore().read(SubfieldRow, tracked(project) / "subfields_by_program.parquet")


# --- Help and exit codes ----------------------------------------------------------------------


def test_help_names_every_option_and_what_the_command_does(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["--help"])

    out = " ".join(capsys.readouterr().out.split())
    assert caught.value.code == 0
    for option in ("--project-root", "--snapshot-id", "--download-id"):
        assert option in out
    assert "offline" in out
    assert "nearest" in out
    assert "gitignored" in out
    assert "provisional" in out


# --- A run ------------------------------------------------------------------------------------


def test_a_run_assigns_every_thesis_to_its_nearest_topics_and_writes_every_record(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    result = run(project, capsys)

    assert result.code == 0, result.err
    ranking = expected_ranking()
    rows = read_assignment(project)
    assert len(rows) == len(THESES) * 3
    by_thesis: dict[str, list[AssignmentRow]] = {}
    for row in rows:
        by_thesis.setdefault(row.doc_code, []).append(row)
    assert list(by_thesis) == [thesis.doc_code for thesis in THESES]  # the vectors' order
    for thesis in THESES:
        mine = by_thesis[thesis.doc_code]
        assert [row.rank for row in mine] == [1, 2, 3]
        assert {row.program for row in mine} == {thesis.program}
        assert [int(row.topic_id.rsplit("T", 1)[1]) for row in mine] == [
            number for number, _ in ranking[thesis.doc_code][:3]
        ]
        for row, (_, cosine) in zip(mine, ranking[thesis.doc_code], strict=False):
            assert row.cosine == pytest.approx(cosine, abs=1e-6)
    # Not circular: theses on the logistics and education axes land on those topics.
    assert by_thesis[THESES[5].doc_code][0].topic_name == "Logística de almacén"
    assert by_thesis[THESES[9].doc_code][0].topic_name == "Aprendizaje virtual"
    assert by_thesis[THESES[9].doc_code][0].subfield_name == "Educación"
    assert sorted(files_of(processed(project))) == [
        "assignment.parquet",
        "revision_temas_openalex.xlsx",
    ]
    assert sorted(files_of(tracked(project))) == [
        "manifest.json",
        "subfields_by_program.parquet",
        "summary.md",
    ]


def test_the_subfields_of_each_program_count_the_rank_one_topics_of_its_theses(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    run(project, capsys)

    ranking = expected_ranking()
    topics = {
        number: record
        for record in synthetic_topics()
        for number in [int(record["id"].rsplit("T", 1)[1])]
    }
    expected: dict[tuple[str, str], int] = {}
    totals: dict[str, int] = {}
    for thesis in THESES:
        record = topics[ranking[thesis.doc_code][0][0]]
        key = (thesis.program, record["subfield"]["display_name"])
        expected[key] = expected.get(key, 0) + 1
        totals[thesis.program] = totals.get(thesis.program, 0) + 1
    found = read_subfields(project)
    assert {(row.program, row.subfield_name): row.theses for row in found} == expected
    for row in found:
        assert row.program_theses == totals[row.program]
        assert row.share == pytest.approx(row.theses / totals[row.program])
    names = {program.key: program.name for program in CONFIG.snapshot.programs}
    assert all(row.program_name == names[row.program] for row in found)
    per_program = [[row.theses for row in found if row.program == key] for key in totals]
    assert all(counts == sorted(counts, reverse=True) for counts in per_program)
    in_file_order = [key for key in names if key in totals]
    assert list(dict.fromkeys(row.program for row in found)) == in_file_order


def test_the_tracked_summary_lists_each_programs_subfields_and_holds_no_thesis_data(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    result = run(project, capsys)

    summary = (tracked(project) / "summary.md").read_text(encoding="utf-8")
    assert "# OpenAlex subfields of the programs, snapshot S1" in summary
    assert f"download `{DOWNLOAD_ID}`" in summary
    assert "provisional" in summary
    assert "Educación" in summary and "Ingeniería industrial" in summary
    assert "| Subfield | Field | Domain | Theses | Share |" in summary
    for thesis in THESES:
        assert thesis.doc_code not in summary
        assert thesis.title not in summary
        assert thesis.doc_code not in result.out
        assert thesis.title not in result.out
    tracked_text = "".join(
        (tracked(project) / name).read_bytes().decode("utf-8", errors="ignore")
        for name in ("summary.md", "manifest.json")
    )
    assert all(thesis.doc_code not in tracked_text for thesis in THESES)


def test_the_manifest_is_written_last_with_every_input_and_output_digest(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    run(project, capsys, git=lambda root, relative: GitState("d" * 40, ("src/x.py",)))

    manifest = json.loads((tracked(project) / "manifest.json").read_text(encoding="utf-8"))
    interim = project.fichas_dir
    assert manifest["snapshot_id"] == SNAPSHOT_ID
    assert manifest["download_id"] == DOWNLOAD_ID
    assert (manifest["winner"], manifest["representation"]) == ("C4", WINNER)
    assert manifest["model_revision"] == "rev-synthetic"
    assert manifest["provisional"] is True
    assert manifest["settings"] == {"top_k": 3, "review_sample_per_program": 6, "seed": 20261211}
    assert manifest["config_sha256"] == sha256(project.root / "config" / "default.yaml")
    assert (manifest["git_commit"], manifest["git_dirty"]) == ("d" * 40, ["src/x.py"])
    assert manifest["counts"] == {
        "theses": 14,
        "topics": 4,
        "programs": 3,
        "assignment_rows": 42,
        "subfield_rows": len(read_subfields(project)),
        "review_sample": 14,
    }
    assert manifest["inputs"] == {
        "topics.jsonl": sha256(
            project.root / "data" / "raw" / "openalex" / "topics" / DOWNLOAD_ID / "topics.jsonl"
        ),
        "topics_manifest.json": sha256(
            project.root
            / "results"
            / "reference"
            / "openalex"
            / "topics"
            / DOWNLOAD_ID
            / "manifest.json"
        ),
        "embeddings_manifest.json": sha256(project.embeddings_manifest),
        "chunks_manifest.json": sha256(interim / "chunks_manifest.json"),
        "fichas_manifest.json": sha256(interim / "fichas_manifest.json"),
        "t19_manifest.json": sha256(project.t19_results / "manifest.json"),
        "default.yaml": sha256(project.root / "config" / "default.yaml"),
        "metadata.jsonl": "m" * 64,
    }
    assert manifest["files"] == {
        name: sha256(tracked(project) / name)
        for name in ("subfields_by_program.parquet", "summary.md")
    }
    assert manifest["data_files"] == {
        name: sha256(processed(project) / name)
        for name in ("assignment.parquet", "revision_temas_openalex.xlsx")
    }
    assert {"python", "numpy", "openpyxl", "pyarrow"} <= set(manifest["versions"])
    assert manifest["seconds"] > 0
    assert manifest["started_at"].startswith("2026-12-11T15:00:00")


def test_the_progress_goes_to_stderr_and_a_summary_without_thesis_text_to_stdout(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    result = run(project, capsys)

    assert "represented 4 of 4 topics" in result.err
    assert f"OpenAlex assignment of snapshot {SNAPSHOT_ID}, download {DOWNLOAD_ID}" in result.out
    assert "Winner C4" in result.out and "provisional" in result.out
    assert "14 theses" in result.out and "4 topics" in result.out
    assert "manifest.json last" in result.out


def test_a_run_repeats_byte_for_byte_and_the_seed_changes_the_sample(
    project: Project, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    twin, other = Project(tmp_path / "twin"), Project(tmp_path / "other")
    shutil.copytree(project.root, twin.root)
    shutil.copytree(project.root, other.root)
    for each in (project, twin, other):
        set_config(each, "review_sample_per_program: 6", "review_sample_per_program: 2")
    set_config(other, "seed: 20261211", "seed: 7")

    for each in (project, twin, other):
        assert run(each, capsys).code == 0

    assert (processed(project) / "assignment.parquet").read_bytes() == (
        processed(twin) / "assignment.parquet"
    ).read_bytes()
    for name in ("subfields_by_program.parquet", "summary.md"):
        assert (tracked(project) / name).read_bytes() == (tracked(twin) / name).read_bytes()

    def sampled(root: Project) -> list[str]:
        sheet = openpyxl.load_workbook(processed(root) / "revision_temas_openalex.xlsx")["Revisión"]
        return [row[0].value for row in sheet.iter_rows(min_row=2)]

    assert sampled(project) == sampled(twin)
    assert len(sampled(project)) == 6  # 2 for each of the three programs
    assert sampled(other) != sampled(project)
    assert len(sampled(other)) == 6


# --- The review workbook ----------------------------------------------------------------------


def test_the_workbook_lists_the_drawn_theses_with_an_empty_verdict_column(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    set_config(project, "review_sample_per_program: 6", "review_sample_per_program: 2")

    run(project, capsys)

    workbook = openpyxl.load_workbook(processed(project) / "revision_temas_openalex.xlsx")
    assert workbook.sheetnames == ["Revisión", "Instrucciones"]
    sheet = workbook["Revisión"]
    assert [cell.value for cell in sheet[1]] == [
        "Código de la tesis",
        "Carrera",
        "Título de la tesis",
        "Tema de OpenAlex asignado",
        "Subcampo",
        "Coseno",
        "¿Pertinente?",
    ]
    rows = list(sheet.iter_rows(min_row=2, values_only=True))
    assert len(rows) == 6
    by_code = {thesis.doc_code: thesis for thesis in THESES}
    names = {program.key: program.name for program in CONFIG.snapshot.programs}
    assignments = {row.doc_code: row for row in read_assignment(project) if row.rank == 1}
    for code, program_name, title, topic, subfield, cosine, verdict in rows:
        assert title == by_code[code].title
        assert topic == assignments[code].topic_name
        assert subfield == assignments[code].subfield_name
        assert cosine == pytest.approx(round(assignments[code].cosine, 4))
        assert verdict is None
        assert program_name == names[by_code[code].program]
    programs = [by_code[code].program for code, *_ in rows]
    assert {program: programs.count(program) for program in set(programs)} == {
        "industrial": 2,
        "sistemas": 2,
        "mecanica": 2,
    }
    validation = sheet.data_validations.dataValidation
    assert [(item.type, item.formula1, str(item.sqref)) for item in validation] == [
        ("list", '"Sí,No,Dudoso"', "G2:G7")
    ]
    assert any(
        "Sí" in str(cell.value) for row in workbook["Instrucciones"].iter_rows() for cell in row
    )


def test_a_program_with_fewer_theses_than_the_sample_gives_them_all(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    run(project, capsys)  # 6 per program: industrial has 6, sistemas 5, mecanica 3

    sheet = openpyxl.load_workbook(processed(project) / "revision_temas_openalex.xlsx")["Revisión"]
    assert sheet.max_row == 1 + 14


# --- Refusals ---------------------------------------------------------------------------------


def test_an_assignment_that_exists_is_never_overwritten(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    run(project, capsys)
    before = (files_of(processed(project)), files_of(tracked(project)))

    again = run(project, capsys)

    assert again.code == 1
    assert "already exists" in again.err
    assert "move" in again.err
    assert (files_of(processed(project)), files_of(tracked(project))) == before


def test_a_workbook_that_may_hold_verdicts_is_never_overwritten_even_without_a_manifest(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    processed(project).mkdir(parents=True)
    workbook = processed(project) / "revision_temas_openalex.xlsx"
    workbook.write_bytes(b"verdicts the user typed")

    result = run(project, capsys)

    assert result.code == 1
    assert "already exists" in result.err
    assert workbook.read_bytes() == b"verdicts the user typed"
    assert files_of(tracked(project)) == {}


def test_a_leftover_assignment_without_a_manifest_is_replaced(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    processed(project).mkdir(parents=True)
    (processed(project) / "assignment.parquet").write_bytes(b"left by a failed run")

    result = run(project, capsys)

    assert result.code == 0, result.err
    assert len(read_assignment(project)) == 42


def test_a_download_that_differs_from_its_manifest_is_refused_and_nothing_is_written(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    data = project.root / "data" / "raw" / "openalex" / "topics" / DOWNLOAD_ID / "topics.jsonl"
    data.write_bytes(data.read_bytes().replace(b"Equipos", b"Equipo2"))

    result = run(project, capsys)

    assert result.code == 1
    assert "topics.jsonl" in result.err and "SHA-256" in result.err
    assert files_of(processed(project)) == {} and files_of(tracked(project)) == {}


def test_a_download_whose_record_count_differs_from_its_manifest_is_refused(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    path = (
        project.root
        / "results"
        / "reference"
        / "openalex"
        / "topics"
        / DOWNLOAD_ID
        / "manifest.json"
    )
    manifest = TopicsManifest.model_validate_json(path.read_text(encoding="utf-8"))
    path.write_text(
        manifest.model_copy(update={"records_written": 5}).model_dump_json(), encoding="utf-8"
    )

    result = run(project, capsys)

    assert result.code == 1
    assert "5" in result.err and "4" in result.err and "records" in result.err
    assert files_of(processed(project)) == {} and files_of(tracked(project)) == {}


def test_a_download_without_its_manifest_or_data_is_refused(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    topics = (
        project.root
        / "results"
        / "reference"
        / "openalex"
        / "topics"
        / DOWNLOAD_ID
        / "manifest.json"
    )
    topics.unlink()

    result = run(project, capsys, "--download-id", DOWNLOAD_ID)

    assert result.code == 1
    assert result.err.startswith("error:")
    assert files_of(processed(project)) == {}


def test_the_latest_download_is_the_default_and_another_can_be_named(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    older = [
        topic_record(number, f"Tema {number}", "equipo falla")
        for number in (90001, 90002, 90010, 90020, 90030)
    ]
    write_download(
        project.root,
        older,
        download_id="20260101T000000Z",
        retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
    )

    default = run(project, capsys)
    first = json.loads((tracked(project) / "manifest.json").read_text(encoding="utf-8"))
    shutil.rmtree(tracked(project))
    shutil.rmtree(processed(project))
    named = run(project, capsys, "--download-id", "20260101T000000Z")
    second = json.loads((tracked(project) / "manifest.json").read_text(encoding="utf-8"))

    assert default.code == 0 and named.code == 0, default.err + named.err
    # The download of 2026-11-06 is later than the one of 2026-01-01.
    assert (first["download_id"], first["counts"]["topics"]) == (DOWNLOAD_ID, 4)
    assert (second["download_id"], second["counts"]["topics"]) == ("20260101T000000Z", 5)


def test_an_unknown_download_id_and_a_missing_download_are_refused(
    project: Project, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    unknown = run(project, capsys, "--download-id", "20250101T000000Z")
    shutil.rmtree(project.root / "results" / "reference" / "openalex" / "topics")
    missing = run(project, capsys)

    assert unknown.code == 1 and unknown.err.startswith("error:")
    assert missing.code == 1 and "openalex_topics" in missing.err
    assert files_of(processed(project)) == {}


def test_a_topic_without_a_description_is_refused_before_the_model_loads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = make_project(tmp_path / "blank")
    records = synthetic_topics()
    records[1]["description"] = ""
    write_download(project.root, records)
    loaded: list[str] = []

    def spy(model_id: str, settings: Any) -> Any:
        loaded.append(model_id)
        return load_fake_encoder(model_id, settings)

    result = run(project, capsys, load_encoder=spy)

    assert result.code == 1
    assert "line 2" in result.err and "description" in result.err
    assert loaded == []
    assert files_of(processed(project)) == {} and files_of(tracked(project)) == {}


def test_more_topics_asked_for_than_the_download_holds_is_refused(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    set_config(project, "top_k: 3", "top_k: 5")

    result = run(project, capsys)

    assert result.code == 1
    assert "top_k" in result.err and "4 topics" in result.err
    assert files_of(processed(project)) == {} and files_of(tracked(project)) == {}


@pytest.mark.parametrize(
    ("problem", "message"),
    [("embeddings", "embeddings_manifest.json"), ("fichas", "fichas")],
)
def test_a_saved_artifact_that_is_missing_or_changed_is_refused_naming_it(
    project: Project, capsys: pytest.CaptureFixture[str], problem: str, message: str
) -> None:
    if problem == "embeddings":
        project.embeddings_manifest.unlink()
    else:
        (project.fichas_dir / "fichas_manifest.json").write_text("{}", encoding="utf-8")

    result = run(project, capsys)

    assert result.code == 1
    assert result.err.strip().splitlines()[-1].startswith("error:")
    assert message in result.err
    assert files_of(processed(project)) == {} and files_of(tracked(project)) == {}


def test_a_model_that_is_not_in_the_cache_or_is_another_revision_is_refused(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    def absent(model_id: str, settings: Any) -> Any:
        raise OSError("not cached")

    def other_revision(model_id: str, settings: Any) -> Any:
        return FakeEncoder(model_id, revision="another-revision")

    missing = run(project, capsys, load_encoder=absent)
    changed = run(project, capsys, load_encoder=other_revision)

    assert missing.code == 1 and "missing" in missing.err
    assert changed.code == 1 and "mismatch" in changed.err
    assert files_of(processed(project)) == {} and files_of(tracked(project)) == {}


def test_a_tracked_text_that_holds_a_string_of_the_snapshot_refuses_every_write(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    result = run(project, capsys, sensitive=frozenset({"ingeniería industrial"}))

    assert result.code == 1
    assert "nothing was written" in result.err
    assert "summary.md" in result.err
    assert "ingeniería industrial" not in result.err.lower()
    assert files_of(processed(project)) == {} and files_of(tracked(project)) == {}


def test_a_tracked_text_that_holds_a_doc_code_refuses_every_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = make_project(tmp_path / "leaky")
    records = synthetic_topics()
    records[0]["subfield"]["display_name"] = f"Subcampo {THESES[0].doc_code}"
    write_download(project.root, records)

    result = run(project, capsys)

    assert result.code == 1
    assert "nothing was written" in result.err
    assert THESES[0].doc_code not in result.err
    assert files_of(processed(project)) == {} and files_of(tracked(project)) == {}


def test_a_second_run_at_the_same_time_is_refused_by_the_lock(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tracked(project)
    folder.mkdir(parents=True)

    with exclusive_run(folder, RuntimeError("held")):
        result = run(project, capsys)

    assert result.code == 1
    assert "another" in result.err and "lock" in result.err
    assert files_of(processed(project)) == {}


def test_an_interruption_exits_with_130_and_leaves_no_record(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupt(model_id: str, settings: Any) -> Any:
        raise KeyboardInterrupt

    result = run(project, capsys, load_encoder=interrupt)

    assert result.code == 130
    assert result.err.strip().splitlines()[-1].startswith("interrupted:")
    assert files_of(processed(project)) == {} and files_of(tracked(project)) == {}


def test_a_git_that_cannot_tell_its_state_stops_the_run_before_any_work(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(root: Path, relative: str) -> GitState:
        raise OSError("git status failed")

    result = run(project, capsys, git=broken)

    assert result.code == 1 and "git status failed" in result.err
    assert files_of(processed(project)) == {} and files_of(tracked(project)) == {}


def test_the_configuration_must_declare_the_assignment_block(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    set_config(project, "  top_k: 3\n  review_sample_per_program", "  review_sample_per_program")

    result = run(project, capsys)

    assert result.code == 1
    assert "openalex_assignment.top_k" in result.err
    assert files_of(processed(project)) == {} and files_of(tracked(project)) == {}


def test_the_module_keeps_its_places_and_names() -> None:
    assert openalex_assign.WORKBOOK_FILE_NAME == "revision_temas_openalex.xlsx"
    assert openalex_assign.RUN_COMMAND == (
        "uv run python -m thematic_redundancy.reference.openalex_assign"
    )
