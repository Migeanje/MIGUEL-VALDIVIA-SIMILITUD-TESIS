"""The app server's lifespan (T28b note 8): it loads the query view's index and the language
model before the server accepts a visit, so that the first proposal does not wait for the model
(31.9 to 65.3 s before; 0.42 s after it, M). ``server.py`` passes it to ``st.App``;
Streamlit starts its runtime first, so the caches it fills are the ones the pages read.

The server starts even when the load fails: the problem goes to the server's log, by its kind
only, and the query page shows its Spanish message when a visitor opens it.
"""

import asyncio
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

LOGGER = logging.getLogger(__name__)


@asynccontextmanager
async def preload_on_start(_app: object) -> AsyncIterator[None]:
    """Load the model with the app's arguments after ``--``, then serve until shutdown."""
    # Imported here, after Streamlit's runtime has started, so that the cached loaders use it.
    from thematic_redundancy.app import ui

    try:
        await asyncio.to_thread(ui.preload, sys.argv[1:])
    except Exception as error:  # The server must start; the query page reports the problem.
        LOGGER.warning(
            "the language model was not loaded at server start: %s", type(error).__name__
        )
    yield
