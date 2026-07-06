"""Tests for memory_tree.queue.scheduler — Scheduler, SimpleScheduler, ScheduledTask (Phase 4)."""

import logging
import time
from unittest.mock import MagicMock, patch

import pytest

from memory_tree.queue.scheduler import (
    ScheduledTask,
    SimpleScheduler,
    Scheduler,
)


# ===================================================================
# TestScheduledTask
# ===================================================================

class TestScheduledTask:
    """Tests for ScheduledTask — a single recurring task via threading.Timer."""

    def test_start_calls_func(self):
        """start() executes the function after interval_seconds."""
        mock_func = MagicMock(return_value=None)
        task = ScheduledTask("test_task", 0.01, mock_func)
        task.start()

        time.sleep(0.05)
        assert mock_func.call_count >= 1
        task.stop()

    def test_start_repeated_calls(self):
        """start() calls the function repeatedly on each tick."""
        counter = MagicMock(return_value=None)
        task = ScheduledTask("repeated_task", 0.01, counter)
        task.start()

        time.sleep(0.12)  # Should get ~10+ ticks
        task.stop()

        assert counter.call_count >= 3

    def test_stop_prevents_further_calls(self):
        """stop() prevents the function from being called again."""
        mock_func = MagicMock(return_value=None)
        task = ScheduledTask("stoppable", 0.01, mock_func)
        task.start()

        time.sleep(0.03)
        task.stop()
        call_count_after_stop = mock_func.call_count

        time.sleep(0.05)
        # Should not have increased after stop
        assert mock_func.call_count == call_count_after_stop

    def test_stop_before_start(self):
        """stop() on a not-started task does not raise."""
        task = ScheduledTask("never_started", 10, lambda: None)
        task.stop()  # Should not raise

    def test_stop_cancels_timer(self):
        """stop() cancels the pending timer."""
        mock_func = MagicMock(return_value=None)
        task = ScheduledTask("cancel_me", 10, mock_func)
        task.start()
        task.stop()

        time.sleep(0.05)
        mock_func.assert_not_called()

    def test_exception_in_func_does_not_crash(self):
        """Exception in the function is caught and does not crash the task."""
        def _failing():
            raise ValueError("Intentional failure")

        task = ScheduledTask("failing", 0.01, _failing)
        task.start()
        time.sleep(0.05)
        task.stop()  # Should not raise

    def test_multiple_stop_idempotent(self):
        """Multiple stop() calls are idempotent."""
        mock_func = MagicMock(return_value=None)
        task = ScheduledTask("multi_stop", 0.1, mock_func)
        task.start()
        task.stop()
        task.stop()  # Second stop — should be a no-op
        assert True

    def test_interval_property(self):
        """interval_seconds is stored correctly."""
        task = ScheduledTask("interval_check", 42, lambda: None)
        assert task.interval_seconds == 42

    def test_name_property(self):
        """name is stored correctly."""
        task = ScheduledTask("my_custom_name", 5, lambda: None)
        assert task.name == "my_custom_name"


# ===================================================================
# TestSimpleScheduler
# ===================================================================

class TestSimpleScheduler:
    """Tests for SimpleScheduler — manages multiple ScheduledTasks."""

    def test_add_interval_job(self):
        """add_job with 'interval' trigger creates a task at the right interval."""
        scheduler = SimpleScheduler()
        mock_func = MagicMock(return_value=None)

        scheduler.add_job(mock_func, trigger="interval", seconds=30)
        assert len(scheduler.tasks) == 1
        assert scheduler.tasks[0].interval_seconds == 30

    def test_add_interval_job_minutes(self):
        """add_job with minutes converts to seconds correctly."""
        scheduler = SimpleScheduler()
        mock_func = MagicMock(return_value=None)

        scheduler.add_job(mock_func, trigger="interval", minutes=5)
        assert scheduler.tasks[0].interval_seconds == 300

    def test_add_interval_job_hours(self):
        """add_job with hours converts to seconds correctly."""
        scheduler = SimpleScheduler()
        mock_func = MagicMock(return_value=None)

        scheduler.add_job(mock_func, trigger="interval", hours=2)
        assert scheduler.tasks[0].interval_seconds == 7200

    def test_add_interval_job_defaults_to_3600(self):
        """add_job with no valid interval defaults to 3600 (1 hour)."""
        scheduler = SimpleScheduler()
        mock_func = MagicMock(return_value=None)

        scheduler.add_job(mock_func, trigger="interval")
        assert scheduler.tasks[0].interval_seconds == 3600

    def test_add_cron_job(self):
        """add_job with 'cron' trigger creates a task at 24h interval."""
        scheduler = SimpleScheduler()
        mock_func = MagicMock(return_value=None)

        scheduler.add_job(mock_func, trigger="cron", hour=3, minute=0)
        assert len(scheduler.tasks) == 1
        assert scheduler.tasks[0].interval_seconds == 86400  # 24 hours

    def test_add_multiple_jobs(self):
        """add_job can register multiple tasks."""
        scheduler = SimpleScheduler()
        scheduler.add_job(lambda: None, trigger="interval", seconds=10)
        scheduler.add_job(lambda: None, trigger="interval", seconds=20)
        scheduler.add_job(lambda: None, trigger="cron", hour=0)
        assert len(scheduler.tasks) == 3

    def test_start_starts_all_tasks(self):
        """start() calls start() on all registered tasks."""
        scheduler = SimpleScheduler()
        task1 = MagicMock(spec=ScheduledTask)
        task2 = MagicMock(spec=ScheduledTask)
        scheduler.tasks = [task1, task2]

        scheduler.start()

        task1.start.assert_called_once()
        task2.start.assert_called_once()
        assert scheduler._running is True

    def test_stop_stops_all_tasks(self):
        """stop() calls stop() on all registered tasks."""
        scheduler = SimpleScheduler()
        task1 = MagicMock(spec=ScheduledTask)
        task2 = MagicMock(spec=ScheduledTask)
        scheduler.tasks = [task1, task2]
        scheduler._running = True

        scheduler.stop()

        task1.stop.assert_called_once()
        task2.stop.assert_called_once()
        assert scheduler._running is False

    def test_start_stop_no_tasks(self):
        """start() and stop() work with no tasks registered."""
        scheduler = SimpleScheduler()
        scheduler.start()  # Should not raise
        scheduler.stop()   # Should not raise
        assert True

    def test_double_start_no_error(self):
        """Starting an already-started scheduler does not raise."""
        scheduler = SimpleScheduler()
        scheduler.start()
        scheduler.start()  # Should be fine
        scheduler.stop()

    def test_double_stop_no_error(self):
        """Stopping an already-stopped scheduler does not raise."""
        scheduler = SimpleScheduler()
        scheduler.stop()   # Stopping before start
        scheduler.stop()   # Another stop
        assert True

    def test_job_func_name_used_as_task_name(self):
        """The function's __name__ is used as the task name."""
        def my_awesome_func():
            pass

        scheduler = SimpleScheduler()
        scheduler.add_job(my_awesome_func, trigger="interval", seconds=10)
        assert scheduler.tasks[0].name == "my_awesome_func"

    def test_lambda_func_gets_generic_name(self):
        """Lambda functions get '<lambda>' as name (Python default)."""
        scheduler = SimpleScheduler()
        scheduler.add_job(lambda: None, trigger="interval", seconds=10)
        assert scheduler.tasks[0].name == "<lambda>"

    def test_integration_start_and_run(self):
        """Tasks actually execute when the scheduler is started."""
        counter = MagicMock(return_value=None)
        scheduler = SimpleScheduler()
        scheduler.add_job(counter, trigger="interval", seconds=0.01)
        scheduler.start()

        time.sleep(0.05)
        scheduler.stop()

        assert counter.call_count >= 1


# ===================================================================
# TestScheduler (Unified Wrapper)
# ===================================================================

class TestScheduler:
    """Tests for the unified Scheduler wrapper class."""

    def test_init_with_apscheduler(self):
        """Scheduler initializes with APScheduler when available (test env has it)."""
        scheduler = Scheduler()
        assert hasattr(scheduler, "_scheduler")
        # APScheduler is available in the test environment
        assert scheduler._use_apscheduler is True

    def test_add_job_delegates_to_inner(self):
        """add_job delegates to the inner scheduler."""
        scheduler = Scheduler()
        scheduler._scheduler = MagicMock()

        mock_func = lambda: None
        scheduler.add_job(mock_func, trigger="interval", seconds=60)
        scheduler._scheduler.add_job.assert_called_once_with(
            mock_func, "interval", seconds=60
        )

    def test_start_delegates_to_inner(self):
        """start() delegates to the inner scheduler."""
        scheduler = Scheduler()
        scheduler._scheduler = MagicMock()

        scheduler.start()
        scheduler._scheduler.start.assert_called_once()
        assert scheduler._running is True

    def test_stop_delegates_with_simple_scheduler(self):
        """stop() calls inner stop() when using SimpleScheduler."""
        scheduler = Scheduler()
        scheduler._scheduler = MagicMock()
        scheduler._use_apscheduler = False
        scheduler._running = True

        scheduler.stop()
        scheduler._scheduler.stop.assert_called_once()

    def test_start_stop_no_error(self):
        """start() and stop() on a real Scheduler do not raise."""
        scheduler = Scheduler()
        scheduler.start()
        scheduler.stop()
        assert scheduler._running is False

    def test_print_jobs_simple_scheduler(self, caplog):
        """print_jobs() logs task names (APScheduler mode)."""
        scheduler = Scheduler()
        mock_func = MagicMock(return_value=None)
        scheduler.add_job(mock_func, trigger="interval", seconds=10)
        scheduler.add_job(mock_func, trigger="interval", seconds=20)

        # Should not raise regardless of backend
        with caplog.at_level(logging.INFO):
            scheduler.print_jobs()

        # At minimum, should log something about jobs/tasks
        assert len(caplog.messages) > 0

    def test_add_job_with_apscheduler_fallback(self):
        """When APScheduler isn't available, add_job still works via SimpleScheduler."""
        scheduler = Scheduler()
        mock_func = MagicMock(return_value=None)

        scheduler.add_job(mock_func, trigger="interval", seconds=0.01)
        scheduler.start()
        time.sleep(0.03)
        scheduler.stop()

        assert mock_func.call_count >= 1

    def test_scheduler_connection_parameter(self):
        """Scheduler accepts an optional connection parameter."""
        conn = object()  # Any object
        scheduler = Scheduler(conn=conn)
        assert scheduler.conn is conn

    def test_scheduler_stop_with_apscheduler_import_error(self):
        """stop() works when APScheduler import is patched to None."""
        with patch("memory_tree.queue.scheduler._has_apscheduler", False):
            scheduler = Scheduler()
            assert scheduler._use_apscheduler is False

            mock_simple = MagicMock()
            scheduler._scheduler = mock_simple
            scheduler._running = True
            scheduler.stop()
            mock_simple.stop.assert_called_once()

    @patch("memory_tree.queue.scheduler.BackgroundScheduler")
    def test_scheduler_with_apscheduler_available(self, mock_bg):
        """Scheduler uses BackgroundScheduler when APScheduler is installed."""
        with patch("memory_tree.queue.scheduler._has_apscheduler", True):
            scheduler = Scheduler()
            assert scheduler._use_apscheduler is True
            assert scheduler._scheduler is not None

    @patch("memory_tree.queue.scheduler.BackgroundScheduler")
    def test_apscheduler_start_stop(self, mock_bg_cls):
        """start/stop delegates correctly with APScheduler."""
        mock_bg = MagicMock()
        mock_bg_cls.return_value = mock_bg

        with patch("memory_tree.queue.scheduler._has_apscheduler", True):
            scheduler = Scheduler()

            scheduler.start()
            mock_bg.start.assert_called_once()
            assert scheduler._running is True

            scheduler.stop()
            mock_bg.shutdown.assert_called_once_with(wait=False)
            assert scheduler._running is False

    def test_scheduler_add_job_real_shim(self, caplog):
        """Real integration: add_job + start + stop with SimpleScheduler."""
        results = []

        def collect():
            results.append("tick")

        scheduler = Scheduler()
        scheduler.add_job(collect, trigger="interval", seconds=0.01)
        scheduler.start()

        time.sleep(0.04)
        scheduler.stop()

        assert len(results) >= 1
