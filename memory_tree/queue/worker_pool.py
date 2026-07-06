"""Worker pool — manages background threads for processing the job queue.

Workers dequeue jobs from the mem_tree_jobs table, dispatch them to
the appropriate handler (seal, append_buffer), and mark them complete
or failed.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from memory_tree.config import QUEUE_POLL_INTERVAL, WORKER_COUNT
from memory_tree.db import get_connection
from memory_tree.queue.job import Job
from memory_tree.queue.seal import handle_seal_job
from memory_tree.queue.append_buffer import handle_append_buffer
from memory_tree.lifecycle.sealer import Sealer

logger = logging.getLogger(__name__)

_JOB_HANDLERS: dict[str, Any] = {
    "seal_l0": handle_seal_job,
    "seal_l1": handle_seal_job,
    "append_buffer": handle_append_buffer,
}


class Worker:
    """A single worker that processes jobs from the queue in a loop.

    Attributes:
        worker_id: Numeric worker identifier.
        _conn_factory: Callable returning a database connection.
        _stop_event: Threading event for signalling shutdown.
        _thread: Background thread reference.
    """

    def __init__(
        self,
        worker_id: int,
        db_path: str | None = None,
    ) -> None:
        self.worker_id = worker_id
        self._db_path = db_path
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start this worker in a background daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"memtree-worker-{self.worker_id}",
            daemon=True,
        )
        self._thread.start()
        logger.info("Worker %d started", self.worker_id)

    def stop(self) -> None:
        """Signal this worker to stop."""
        self._stop_event.set()

    @property
    def is_running(self) -> bool:
        """Check if this worker's thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    def _run_loop(self) -> None:
        """Main worker loop: dequeue → process → complete/fail."""
        conn = get_connection(self._db_path)
        sealer = Sealer()

        try:
            while not self._stop_event.is_set():
                try:
                    job = Job.dequeue(conn, kinds=list(_JOB_HANDLERS.keys()))
                    if job is None:
                        # No work — sleep before polling again
                        self._stop_event.wait(QUEUE_POLL_INTERVAL)
                        continue

                    success = self.process_job(job, conn, sealer)
                    if success:
                        job.complete(conn)
                        logger.info(
                            "Worker %d: completed job %d (%s)",
                            self.worker_id,
                            job.job_id,
                            job.kind,
                        )
                    else:
                        job.fail(conn, "Handler returned False")
                        logger.warning(
                            "Worker %d: failed job %d (%s)",
                            self.worker_id,
                            job.job_id,
                            job.kind,
                        )
                except Exception as exc:
                    logger.error(
                        "Worker %d: error processing job: %s",
                        self.worker_id,
                        exc,
                    )
                    time.sleep(1)
        finally:
            conn.close()

    def process_job(
        self,
        job: Job,
        conn: Any,
        sealer: Sealer,
    ) -> bool:
        """Dispatch a job to its handler.

        Args:
            job: The job to process.
            conn: Database connection.
            sealer: Sealer instance for LLM summarization.

        Returns:
            True if the handler succeeded.
        """
        handler = _JOB_HANDLERS.get(job.kind)
        if handler is None:
            logger.warning("No handler for job kind: %s", job.kind)
            return False

        if job.kind.startswith("seal_"):
            return handler(job, conn, sealer)
        else:
            return handler(job, conn)


class WorkerPool:
    """Pool of background workers for job queue processing.

    Manages a collection of Worker instances and provides start/stop
    lifecycle management.

    Attributes:
        worker_count: Number of workers.
        _workers: List of Worker instances.
    """

    def __init__(
        self,
        worker_count: int = WORKER_COUNT,
        db_path: str | None = None,
    ) -> None:
        self.worker_count = worker_count
        self._db_path = db_path
        self._workers: list[Worker] = []
        self._lock = threading.Lock()

    def start(self) -> None:
        """Start all workers in the pool."""
        with self._lock:
            if self._workers:
                logger.warning("Worker pool already started")
                return
            self._workers = [
                Worker(i, db_path=self._db_path)
                for i in range(self.worker_count)
            ]
            for w in self._workers:
                w.start()
            logger.info("Worker pool started with %d workers", self.worker_count)

    def stop(self) -> None:
        """Signal all workers to stop."""
        with self._lock:
            for w in self._workers:
                w.stop()
            self._workers.clear()
            logger.info("Worker pool stopped")

    def is_running(self) -> bool:
        """Check if any workers are alive.

        Returns:
            True if at least one worker thread is running.
        """
        with self._lock:
            return any(w.is_running for w in self._workers)
