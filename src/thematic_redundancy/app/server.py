"""The app's server entry point (T28b note 8), from the project root::

    uv run streamlit run src/thematic_redundancy/app/server.py [-- [--project-root PATH]
        [--snapshot-id ID]]

It serves the app of ``main.py``, with the same arguments, as an ``st.App`` whose lifespan
(:mod:`thematic_redundancy.app.startup`) loads the query view's index and the language model
before the server accepts a visit: the server takes longer to start, and the first proposal no
longer waits for the model. ``streamlit run`` finds :data:`app` in this file and serves it.
"""

import streamlit as st

from thematic_redundancy.app.registry import APP_DIR, MAIN_SCRIPT
from thematic_redundancy.app.startup import preload_on_start

app = st.App(str(APP_DIR / MAIN_SCRIPT), lifespan=preload_on_start)
