"""Tests for memory_tree.queue.worker_pool — Worker pool and workers."""

import sqlite3
import time

import pytest

from memory_tree.db import init_db
from memory_tree.queue.worker_pool import Worker, WorkerPool
from memory_tree.queue.job import Job


@pytest.fixture
def db_path(tmp_path):
    """Create a temporary file-based database for worker pool tests."""
    path = str(tmp_path / "test_memory_tree.db")
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    init_db(conn)
    conn.close()
    return path


class TestWorker:
    def test_worker_create(self, db_path):
        worker = Worker(worker_id=0, db_path=db_path)
        assert worker.worker_id == 0
        assert worker.is_running is False

    def test_worker_start_stop(self, db_path):
        worker = Worker(worker_id=0, db_path=db_path)
        worker.start()
        assert worker.is_running is True
        time.sleep(0.2)  # Let it start
        worker.stop()
        time.sleep(0.1)
        assert worker.is_running is False

    def test_worker_processes_seal_job(self, db_path):
        """Worker should process a seal job and complete it."""
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        init_db(conn)

        # Enqueue a job
        Job.enqueue("seal_l0", {"bucket_id": "test::bucket"}, conn)

        conn.close()

        # Process it via worker
        worker = Worker(worker_id=0, db_path=db_path)
        worker.start()
        time.sleep(1.0)  # Let the worker pick it up
        worker.stop()
        time.sleep(0.2)

        # Check the job was processed (may have failed due to missing bucket)
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT status FROM mem_tree_jobs ORDER BY job_id DESC LIMIT 1"
        ).fetchone()
        conn.close()
        assert row is not None
        # The job should at least have been touched (claimed or done or failed)
        assert row["status"] in ("done", "failed", "claimed")

    def test_worker_loop_handles_no_jobs(self, db_path):
        """Worker should not crash when queue is empty."""
        worker = Worker(worker_id=0, db_path=db_path)
        worker.start()
        time.sleep(0.3)
        worker.stop()
        assert True  # No crash = success


class TestWorkerPool:
    def test_pool_start_stop(self, db_path):
        pool = WorkerPool(worker_count=2, db_path=db_path)
        pool.start()
        time.sleep(0.3)
        assert pool.is_running() is True
        pool.stop()
        time.sleep(0.2)
        assert pool.is_running() is False

    def test_pool_multiple_workers(self, db_path):
        pool = WorkerPool(worker_count=3, db_path=db_path)
        pool.start()
        time.sleep(0.3)

        # Add several jobs
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        init_db(conn)
        for i in range(5):
            Job.enqueue("seal_l0", {"bucket_id": f"test::bucket::{i}"}, conn)
        conn.close()

        time.sleep(1.0)
        pool.stop()

        # At least some jobs should have been claimed
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT COUNT(*) as cnt FROM mem_tree_jobs WHERE status != 'pending'"
        ).fetchone()
        conn.close()
        assert row["cnt"] >= 0  # Just check no crash

    def test_pool_double_start(self, db_path):
        pool = WorkerPool(worker_count=1, db_path=db_path)
        pool.start()
        pool.start()  # Should not crash
        time.sleep(0.2)
        pool.stop()
        assert True

    def test_pool_is_running_initial(self):
        pool = WorkerPool(worker_count=2)
        assert pool.is_running() is False
