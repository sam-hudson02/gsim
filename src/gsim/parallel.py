"""Worker-pool helpers shared by the CLI and the GUI."""

import os


def default_workers() -> int:
    """
    GSIM_WORKERS if set, else half the CPUs this process may use (at least
    1). Half, because the work gains little from hyperthreads and the rest
    of the machine still needs a core.
    """
    if env := os.environ.get("GSIM_WORKERS"):
        return max(1, int(env))
    return max(1, (os.process_cpu_count() or 2) // 2)
