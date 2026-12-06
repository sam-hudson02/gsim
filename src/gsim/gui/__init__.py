"""Browser GUI for gsim, built on Streamlit. Needs the gui extra:

    uv sync --extra gui        (or: uv tool install '.[gui]')
    gsim gui
"""

import sys
from pathlib import Path

APP = Path(__file__).with_name("app.py")

# Serve on this machine only, send Streamlit no usage statistics, and hide
# the hosting menu. Arguments passed to launch() come later and win.
DEFAULT_ARGS = [
    "--server.address", "localhost",
    "--browser.gatherUsageStats", "false",
    "--client.toolbarMode", "minimal",  # no Deploy button
]


def launch(args: list[str] | None = None) -> None:
    """Start the Streamlit server on app.py. Extra args go to `streamlit run`."""
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", str(APP), *DEFAULT_ARGS, *(args or [])]
    sys.exit(stcli.main())
