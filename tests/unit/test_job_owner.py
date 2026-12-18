"""Unit tests for cogmaps.jobs.owner: telling a live job owner from a stopped one."""
from __future__ import annotations

import os

from cogmaps.jobs.owner import _identity, current_owner, owner_alive
from tests.unit.processes import DEAD_OWNER, live_process


def test_this_process_is_alive():
    assert owner_alive(current_owner())


def test_another_running_process_is_alive_until_it_stops():
    with live_process() as owner:
        assert owner_alive(owner)
    assert not owner_alive(owner)


def test_a_stopped_process_is_gone():
    assert not owner_alive(DEAD_OWNER)


def test_jobs_recorded_without_an_owner_count_as_orphans():
    assert not owner_alive(None)
    assert not owner_alive("")
    assert not owner_alive("not-a-pid")


def test_a_reused_pid_is_not_the_recorded_owner():
    """A PID taken by a later process (after a reboot, say) doesn't keep the job alive."""
    pid, boot, start = current_owner().split(":")
    assert not owner_alive(f"{pid}:{boot}:{int(start) - 1}")
    assert not owner_alive(f"{pid}:another-boot:{start}")


def test_on_linux_the_owner_carries_boot_and_start_time():
    assert _identity(os.getpid()).count(":") == 2
