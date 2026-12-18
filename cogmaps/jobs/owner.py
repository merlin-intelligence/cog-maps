"""Which process owns a background job, and whether that process still runs.

The Streamlit app and the API can run at the same time on the same ``user_data/``,
each with its own job queues. A job store must then tell a job interrupted by a
crash or a restart (to mark failed) from one another live process is running.
Each job records its owner; a pending or running job whose owner is gone is
an orphan.

On Linux the owner is ``pid:boot_id:start_time``, so a PID reused after a reboot
or by a later process is not mistaken for the owner. Elsewhere it is the PID alone.
"""
from __future__ import annotations

import os
from functools import cache


def _boot_id() -> str | None:
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as f:
            return f.read().strip()
    except OSError:
        return None


def _start_time(pid: int) -> str | None:
    """The process's start time in clock ticks since boot (field 22 of /proc/<pid>/stat)."""
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as f:
            stat = f.read()
    except OSError:
        return None
    # The command name (field 2) is in parentheses and may hold spaces or parentheses.
    fields = stat[stat.rfind(")") + 2 :].split()
    return fields[19] if len(fields) > 19 else None


def _identity(pid: int) -> str:
    boot, start = _boot_id(), _start_time(pid)
    return f"{pid}:{boot}:{start}" if boot and start else str(pid)


@cache
def current_owner() -> str:
    """This process, as recorded on the jobs it creates."""
    return _identity(os.getpid())


def owner_alive(owner: str | None) -> bool:
    """Whether the process recorded as ``owner`` still runs.

    ``None`` (jobs created before owners were recorded) counts as gone: those jobs
    were marked failed on every start before, and still are.
    """
    if not owner:
        return False
    if owner == current_owner():
        return True
    pid_text, _, rest = owner.partition(":")
    try:
        pid = int(pid_text)
    except ValueError:
        return False
    if rest:
        # Recorded with its boot and start time: alive only if the same process still is.
        return _identity(pid) == owner
    if os.name != "posix":
        # os.kill would terminate the process on Windows: no safe probe, so treat
        # it as gone, as every job was before owners were recorded.
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # Alive, owned by another user.
    except OSError:
        return False
    return True


INTERRUPTED_MESSAGE = "Interrupted: the process running this job stopped (restart or crash)."


def fail_orphaned_jobs(conn, jobs_table: str, logs_table: str, now: str) -> int:
    """Mark failed the pending or running jobs of ``jobs_table`` whose owner is gone,
    with a line in ``logs_table`` saying why. Returns how many were marked."""
    rows = conn.execute(
        f"SELECT id, owner FROM {jobs_table} WHERE status IN ('pending', 'running')"  # noqa: S608
    ).fetchall()
    orphans = [row["id"] for row in rows if not owner_alive(row["owner"])]
    for job_id in orphans:
        updated = conn.execute(
            f"UPDATE {jobs_table} SET status='failed', updated_at=? "  # noqa: S608
            "WHERE id=? AND status IN ('pending', 'running')",
            (now, job_id),
        ).rowcount
        if updated:
            conn.execute(
                f"INSERT INTO {logs_table} (job_id, message) VALUES (?, ?)",  # noqa: S608
                (job_id, INTERRUPTED_MESSAGE),
            )
    return len(orphans)
