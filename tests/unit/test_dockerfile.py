"""The app's Dockerfile (T29) stays in step with the project it packages."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_the_base_image_is_the_projects_python_slim() -> None:
    version = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    assert re.findall(r"^FROM (\S+)$", DOCKERFILE, flags=re.MULTILINE) == [f"python:{version}-slim"]


def test_uv_is_pinned_to_the_documented_version() -> None:
    environment = (ROOT / "docs" / "reproducibility" / "environment.md").read_text(encoding="utf-8")
    documented = re.search(r"^\| uv \| ([0-9.]+) \|", environment, flags=re.MULTILINE)
    assert documented is not None
    assert f"pip install --no-cache-dir uv=={documented.group(1)}" in DOCKERFILE


def test_the_image_installs_the_lock_offline_and_loads_models_offline() -> None:
    assert DOCKERFILE.count("uv sync --frozen --no-dev") == 2
    # UV_NO_CACHE keeps uv's download cache (about 2.1 GB on the first build) out of the image.
    for setting in (
        "UV_NO_CACHE=1",
        "UV_PYTHON_DOWNLOADS=never",
        "HF_HUB_OFFLINE=1",
        "TRANSFORMERS_OFFLINE=1",
    ):
        assert setting in DOCKERFILE
    assert "--server.address=0.0.0.0" in DOCKERFILE
    # The server entry point loads the language model before the container accepts a visit.
    assert '"streamlit", "run", "src/thematic_redundancy/app/server.py"' in DOCKERFILE
    # Without a browser address, a wildcard server address makes Streamlit look up the public IP.
    assert '"--browser.serverAddress=localhost"' in DOCKERFILE


def test_the_app_never_imports_spacy_so_the_image_may_leave_its_model_out() -> None:
    assert DOCKERFILE.count("--no-install-package es-core-news-md") == 2
    probe = (
        "import importlib, pkgutil, sys\n"
        "import thematic_redundancy.app as app\n"
        "for module in pkgutil.iter_modules(app.__path__):\n"
        "    importlib.import_module('thematic_redundancy.app.' + module.name)\n"
        "roots = {name.split('.')[0] for name in sys.modules}\n"
        "print(sorted(roots & {'spacy', 'es_core_news_md'}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True, cwd=ROOT
    )
    assert result.stdout.strip().splitlines()[-1] == "[]"
