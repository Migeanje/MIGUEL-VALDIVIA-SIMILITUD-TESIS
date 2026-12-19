# The app (T28) in a container (T29, O07): python:3.13-slim, uv, the dependencies pinned in uv.lock
# with CPU-only torch. Nothing of the corpus is in the image: data/, results/ and the Hugging Face
# model cache are mounted read-only at run time (docs/reproducibility/how_to_run.md, "The app in
# Docker"), and the models load offline from that cache.
#
# The image holds what the app needs. es-core-news-md, spaCy's Spanish model, is left out: the
# app never loads it (only the full cleaning of T09 does), and the lock fetches it from GitHub.

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

RUN pip install --no-cache-dir uv==0.12.22

WORKDIR /app

# The dependencies first, so a code change reuses their layer.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --no-install-package es-core-news-md

COPY src ./src
COPY config ./config
COPY .streamlit ./.streamlit
RUN uv sync --frozen --no-dev --no-install-package es-core-news-md

EXPOSE 8501

# The project's .streamlit/config.toml serves localhost only; a container must listen on every
# interface so that the published port reaches it. Listening on 0.0.0.0 with no browser address
# makes Streamlit ask checkip.amazonaws.com for the machine's public IP, only to print it: the
# browser address localhost (the published port is opened at http://localhost:8501) stops that
# request, so the container makes none. server.py loads the language model before the server
# accepts a visit (T28b note 8).
CMD ["uv", "run", "--frozen", "--no-sync", "streamlit", "run", "src/thematic_redundancy/app/server.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.serverAddress=localhost"]
