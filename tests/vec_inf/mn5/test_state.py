"""Tests for local job state."""

from pathlib import Path

import pytest

from vec_inf.mn5.state import JobRecord, StateStore


def test_state_round_trip_and_update(tmp_path: Path) -> None:
    """Job records are securely persisted and updated."""
    store = StateStore(tmp_path)
    record = JobRecord(
        job_id="12345",
        model_name="Model",
        remote_host="alice@alogin1.bsc.es",
    )

    store.save(record)
    updated = store.update("12345", local_port=5678, tunnel_pid=42)

    assert store.load("12345") == updated
    assert updated.local_port == 5678
    assert store.list() == [updated]


def test_state_rejects_non_slurm_ids(tmp_path: Path) -> None:
    """State paths cannot be escaped through an invalid job ID."""
    store = StateStore(tmp_path)
    with pytest.raises(ValueError):
        store.load("../../etc/passwd")
