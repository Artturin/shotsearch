"""Background work for the TUI: Textual thread workers that report back through messages.

The mirror of gui/workers.py. The core knows nothing about Textual: `Tasks.run_task`
calls a core function on a worker thread and turns its return value, exception and
progress callback into messages, which Textual delivers on the app's own thread.
"""
from __future__ import annotations

from collections.abc import Callable

from textual import work
from textual.message import Message

from shotsearch.core import ModelStatus, ProgressEvent


class TaskFinished(Message):
    """A background call returned. `request` is the id it was started with, so a handler
    can drop results that a newer request has overtaken."""

    def __init__(self, kind: str, request: int, result: object):
        super().__init__()
        self.kind, self.request, self.result = kind, request, result


class TaskFailed(Message):
    def __init__(self, kind: str, request: int, error: Exception):
        super().__init__()
        self.kind, self.request, self.error = kind, request, error


class TaskProgress(Message):
    def __init__(self, kind: str, request: int, event: ProgressEvent):
        super().__init__()
        self.kind, self.request, self.event = kind, request, event


class ModelStatusChanged(Message):
    """The ModelManager's status callback (any thread), re-posted as a message."""

    def __init__(self, status: ModelStatus):
        super().__init__()
        self.status = status


class Tasks:
    """Mixin for an App, Screen or Widget: run a blocking call off the UI thread.

    The messages are posted to the object that started the task, so its
    `on_task_finished` / `on_task_failed` / `on_task_progress` handle them.
    """

    def run_task(self, kind: str, request: int, fn: Callable, *, with_progress: bool = False):
        """Call `fn()` (or `fn(progress=...)`) in a thread worker; `kind` names the task for the handlers."""
        self._task_worker(kind, request, fn, with_progress)

    @work(thread=True, exit_on_error=False)
    def _task_worker(self, kind: str, request: int, fn: Callable, with_progress: bool):
        try:
            if with_progress:
                result = fn(progress=lambda event: self.post_message(TaskProgress(kind, request, event)))
            else:
                result = fn()
        except Exception as e:  # noqa: BLE001 - reported to the UI thread, which decides
            self.post_message(TaskFailed(kind, request, e))
        else:
            self.post_message(TaskFinished(kind, request, result))
