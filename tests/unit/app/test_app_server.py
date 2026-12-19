"""The app's server entry point (T28b note 8): ``server.py`` serves ``main.py`` as an ``st.App``
whose lifespan loads the query view's index and the language model before the server accepts a
visit, so that the first proposal does not wait for the model."""

import asyncio
import logging
import subprocess
import sys

import pytest
from app_artifacts import FakeEncoder, Project, load_fake_counter, load_fake_encoder
from streamlit.testing.v1 import AppTest
from streamlit.web.server.app_discovery import discover_asgi_app

from thematic_redundancy.app import startup, ui
from thematic_redundancy.app.registry import APP_DIR, MAIN_SCRIPT, SERVER_SCRIPT

TIMEOUT = 120


@pytest.fixture
def counted_loads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The stand-in models, with every load of the encoder recorded."""
    loads: list[str] = []

    def load_encoder(model_id: str, settings) -> FakeEncoder:
        loads.append(model_id)
        return load_fake_encoder(model_id, settings)

    monkeypatch.setattr("thematic_redundancy.app.query.load_sentence_encoder", load_encoder)
    monkeypatch.setattr("thematic_redundancy.app.query.load_token_counter", load_fake_counter)
    FakeEncoder.texts.clear()
    return loads


def queried(project: Project, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    """Submit one invented proposal on the query page, as a visitor does."""
    monkeypatch.setattr("sys.argv", project.argv())
    app = AppTest.from_file(str(APP_DIR / MAIN_SCRIPT), default_timeout=TIMEOUT)
    app.run()
    app.switch_page("query_view.py")
    app.run()
    app.text_input(key="query_title").input("Plan de mantenimiento preventivo de una planta")
    app.text_area(key="query_abstract").input("Mantenimiento preventivo de cada equipo.")
    app.button(key="query_submit").click()
    app.run()
    return app


def test_streamlit_runs_the_server_script_as_an_st_app() -> None:
    found = discover_asgi_app(APP_DIR / SERVER_SCRIPT)

    assert found.is_asgi_app
    assert found.app_name == "app"


def test_the_server_serves_main_py_with_the_preloading_lifespan() -> None:
    # In a separate process: an st.App pins a process-wide script directory when it is built.
    probe = (
        "from thematic_redundancy.app import server, startup\n"
        "print(server.app.script_path.name,\n"
        "      server.app._user_lifespan is startup.preload_on_start)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True, cwd=APP_DIR
    )
    assert result.stdout.split() == [MAIN_SCRIPT, "True"]


def test_preload_loads_the_model_once_and_the_query_page_reuses_it(
    project: Project, monkeypatch: pytest.MonkeyPatch, counted_loads: list[str]
) -> None:
    assert ui.preload(project.argv()[1:]) is True
    assert len(counted_loads) == 1

    app = queried(project, monkeypatch)

    assert not app.exception
    assert not app.error
    assert len(counted_loads) == 1
    assert FakeEncoder.texts, "the proposal was not encoded"


def test_without_preload_the_first_query_loads_the_model(
    project: Project, monkeypatch: pytest.MonkeyPatch, counted_loads: list[str]
) -> None:
    app = queried(project, monkeypatch)

    assert not app.exception
    assert len(counted_loads) == 1


def test_preload_reports_a_missing_model_and_leaves_it_to_the_page(
    project: Project, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def missing(model_id: str, settings) -> FakeEncoder:
        raise OSError(f"modules.json of {model_id} is not in the local cache")

    monkeypatch.setattr("thematic_redundancy.app.query.load_sentence_encoder", missing)
    monkeypatch.setattr("thematic_redundancy.app.query.load_token_counter", load_fake_counter)

    with caplog.at_level(logging.WARNING, logger=ui.LOGGER.name):
        assert ui.preload(project.argv()[1:]) is False

    (record,) = [r for r in caplog.records if r.name == ui.LOGGER.name]
    assert "language model cannot be used" in record.getMessage()
    assert "missing" in record.getMessage()
    assert record.exc_info is None


def test_preload_reports_missing_artifacts(
    project: Project, caplog: pytest.LogCaptureFixture, fake_models
) -> None:
    project.embeddings_manifest.unlink()

    with caplog.at_level(logging.WARNING, logger=ui.LOGGER.name):
        assert ui.preload(project.argv()[1:]) is False

    assert any("saved artifact cannot be used" in r.getMessage() for r in caplog.records)


def test_preload_reports_refused_arguments(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=ui.LOGGER.name):
        assert ui.preload(["--unknown"]) is False

    assert any("arguments were refused" in r.getMessage() for r in caplog.records)


def run_lifespan() -> None:
    async def enter_and_leave() -> None:
        async with startup.preload_on_start(object()):
            pass

    asyncio.run(enter_and_leave())


def test_the_lifespan_preloads_with_the_arguments_after_the_double_dash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[list[str]] = []
    monkeypatch.setattr("sys.argv", ["server.py", "--snapshot-id", "S1"])
    monkeypatch.setattr(ui, "preload", lambda argv: seen.append(list(argv)) or True)

    run_lifespan()

    assert seen == [["--snapshot-id", "S1"]]


def test_the_server_starts_even_when_the_preload_fails(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(argv) -> bool:
        raise MemoryError("not enough memory")

    monkeypatch.setattr(ui, "preload", broken)

    with caplog.at_level(logging.WARNING, logger=startup.LOGGER.name):
        run_lifespan()

    (record,) = [r for r in caplog.records if r.name == startup.LOGGER.name]
    assert record.getMessage() == "the language model was not loaded at server start: MemoryError"
    assert record.exc_info is None
