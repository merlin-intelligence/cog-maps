"""Job owners for the job store tests: another process, alive or stopped."""
from __future__ import annotations

import subprocess
from collections.abc import Iterator
from contextlib import contextmanager

from cogmaps.jobs.owner import _identity


@contextmanager
def live_process() -> Iterator[str]:
    """Another running process, as a job store records its owner; stopped on exit."""
    process = subprocess.Popen(["sleep", "60"])
    try:
        yield _identity(process.pid)
    finally:
        process.kill()
        process.wait()


def _stopped_owner() -> str:
    with live_process() as owner:
        pass
    return owner


# A process that has stopped since it recorded its jobs.
DEAD_OWNER = _stopped_owner()
