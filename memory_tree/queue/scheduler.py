"""Scheduler — cron-driven tasks for the Memory Tree pipeline.

Uses a SimpleScheduler based on threading.Timer when APScheduler
is not available.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable

logger = logging.getLogger(__name__)

# Attempt optional APScheduler import
_has_apscheduler = False
try:
    from apscheduler.schedulers.background import BackgroundScheduler

    _has_apscheduler = True
except ImportError:
    BackgroundScheduler = None  # type: ignore[assignment]


class ScheduledTask:
    """A single recurring task driven by threading.Timer."""

    def __init__(
        self,
        name: str,
        interval_seconds: int,
        func: Callable[[], Any],
    ) -> None:
        self.name = name
        self.interval_seconds = interval_seconds
        self.func = func
        self._timer: threading.Timer | None = None
        self._running = False

    def start(self) -> None:
        """Start the recurring task."""
        self._running = True
        self._schedule_next()

    def stop(self) -> None:
        """Stop the recurring task."""
        self._running = False
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _schedule_next(self) -> None:
        if not self._running:
            return
        self._timer = threading.Timer(self.interval_seconds, self._tick)
        self._timer.daemon = True
        self._timer.start()

    def _tick(self) -> None:
        if not self._running:
            return
        try:
            self.func()
        except Exception as exc:
            logger.error("Scheduled task '%s' failed: %s", self.name, exc)
        self._schedule_next()


class SimpleScheduler:
    """Simplified scheduler using threading.Timer.

    Does not require APScheduler. Handles multiple periodic tasks
    with configurable intervals.
    """

    def __init__(self) -> None:
        self.tasks: list[ScheduledTask] = []
        self._running = False

    def add_job(
        self,
        func: Callable[[], Any],
        trigger: str = "interval",
        **kwargs: Any,
    ) -> None:
        """Add a periodic job.

        Args:
            func: The callable to execute.
            trigger: 'interval' (seconds/minutes/hours) or 'cron' (hour/minute).
            **kwargs: Interval in seconds/minutes/hours, or cron hour/minute.
        """
        name = getattr(func, "__name__", f"task_{len(self.tasks)}")

        if trigger == "interval":
            seconds = kwargs.get("seconds", 0)
            minutes = kwargs.get("minutes", 0)
            hours = kwargs.get("hours", 0)
            interval = seconds + minutes * 60 + hours * 3600
            if interval <= 0:
                interval = 3600

            task = ScheduledTask(name, interval, func)
            self.tasks.append(task)
            logger.info("Added interval job '%s' (every %ds)", name, interval)

        elif trigger == "cron":
            # Convert cron to 24h interval
            interval = 24 * 3600
            task = ScheduledTask(name, interval, func)
            self.tasks.append(task)
            hour = kwargs.get("hour", 3)
            minute = kwargs.get("minute", 0)
            logger.info(
                "Added cron job '%s' (daily ~%02d:%02d UTC)",
                name, hour, minute,
            )

    def start(self) -> None:
        """Start all scheduled tasks."""
        self._running = True
        for task in self.tasks:
            task.start()
        logger.info(
            "SimpleScheduler started with %d task(s)", len(self.tasks)
        )

    def stop(self) -> None:
        """Stop all scheduled tasks."""
        self._running = False
        for task in self.tasks:
            task.stop()
        logger.info("SimpleScheduler stopped")


class Scheduler:
    """Unified scheduler wrapper.

    Uses APScheduler BackgroundScheduler when available; falls back
    to SimpleScheduler (threading.Timer).
    """

    def __init__(self, conn: sqlite3.Connection | None = None) -> None:
        self.conn = conn

        if _has_apscheduler and BackgroundScheduler is not None:
            self._scheduler = BackgroundScheduler()  # type: ignore
            self._use_apscheduler = True
            logger.info("Using APScheduler BackgroundScheduler")
        else:
            self._scheduler = SimpleScheduler()
            self._use_apscheduler = False
            logger.info("Using SimpleScheduler (APScheduler not available)")

        self._running = False

        # Optional: register curator periodic task if connection is available
        if conn is not None:
            try:
                from memory_tree.curator.curator_job import handle_curator_job
                from memory_tree.config import CURATOR_INTERVAL_HOURS

                self.add_job(
                    lambda: handle_curator_job({"db_path": None}),
                    "interval",
                    hours=CURATOR_INTERVAL_HOURS,
                )
                logger.info(
                    "Curator task registered (every %d hours)",
                    CURATOR_INTERVAL_HOURS,
                )
            except ImportError:
                logger.info(
                    "Curator module not available — skipping curator task"
                )
            except Exception:
                logger.warning(
                    "Failed to register curator task (non-fatal)"
                )

    def start(self) -> None:
        """Start the scheduler."""
        self._running = True
        self._scheduler.start()
        logger.info("Scheduler started")

    def stop(self) -> None:
        """Stop the scheduler."""
        self._running = False
        if self._use_apscheduler:
            self._scheduler.shutdown(wait=False)
        else:
            self._scheduler.stop()
        logger.info("Scheduler stopped")

    def add_job(
        self,
        func: Callable[[], Any],
        trigger: str = "interval",
        **kwargs: Any,
    ) -> None:
        """Add a job to the scheduler."""
        if self._use_apscheduler:
            self._scheduler.add_job(func, trigger, **kwargs)
        else:
            self._scheduler.add_job(func, trigger, **kwargs)

    def print_jobs(self) -> None:
        """Print current scheduled jobs."""
        if self._use_apscheduler:
            jobs = self._scheduler.get_jobs()
            logger.info("APScheduler jobs: %s", [j.name for j in jobs])
        else:
            tasks = self._scheduler.tasks
            logger.info("SimpleScheduler tasks: %s", [t.name for t in tasks])
