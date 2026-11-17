"""Background work for the TUI: Textual thread workers that report back through messages.

The mirror of gui/workers.py. The core knows nothing about Textual: `Tasks.run_task`
calls a core function on a worker thread and turns its return value, exception and
progress callback into messages, which Textual delivers on the app's own thread.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from textual import work
from textual.message import Message

from shotsearch.core import ModelStatus, ProgressEvent

if TYPE_CHECKING:
    from shotsearch.tui.app import ShotSearchApp


class TaskFinished(Message):
    """A background call returned. `request` is the id it was started with, so a handler
    can drop results that a newer request has overtaken."""

    def __init__(self, kind: str, request: int, result: Any):  # whatever the call returned: `kind` says what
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


class WriteDone(Message):
    """A write task's thread has ended (returned, failed or was cancelled): the app's write slot
    `token` is free again. Posted to the app, which outlives the screen that started the write."""

    def __init__(self, token: int):
        super().__init__()
        self.token = token


class TaskEnded(Message):
    """A task's thread is done with the index (returned, failed or was cancelled). Posted to the app,
    which closes an index it has switched away from once the tasks that were using it have ended."""

    def __init__(self, task_id: int):
        super().__init__()
        self.task_id = task_id


class Tasks:
    """Mixin for an App, Screen or Widget: run a blocking call off the UI thread.

    The messages are posted to the object that started the task, so its
    `on_task_finished` / `on_task_failed` / `on_task_progress` handle them.
    """

    if TYPE_CHECKING:
        @property
        def app(self) -> ShotSearchApp: ...  # Textual says App; every task runs in ShotSearchApp

    def run_task(self, kind: str, request: int, fn: Callable, *, with_progress: bool = False,
                 write: str | None = None) -> bool:
        """Call `fn()` (or `fn(progress=...)`) in a thread worker; `kind` names the task for the handlers.

        A task that writes to the index names what it does in `write` ("indexing"). Writes run one
        at a time: while another is running, this one is refused (the app says so) and False is
        returned. A write's worker belongs to the app, not to a screen: leaving the screen only
        cancels the run through its CancelToken, and the slot stays taken until the thread ends."""
        app = self.app
        if write is None:
            self._task_worker(app, self, kind, request, fn, with_progress, None, app.task_started())
            return True
        token = app.begin_write(write)
        if token is None:
            return False
        app._task_worker(app, self, kind, request, fn, with_progress, token, app.task_started())
        return True

    @work(thread=True, exit_on_error=False)
    def _task_worker(self, app, target, kind: str, request: int, fn: Callable, with_progress: bool,
                     write_token: int | None, task_id: int):
        try:
            if with_progress:
                result = fn(progress=lambda event: target.post_message(TaskProgress(kind, request, event)))
            else:
                result = fn()
        except Exception as e:  # noqa: BLE001 - reported to the UI thread, which decides
            target.post_message(TaskFailed(kind, request, e))
        else:
            target.post_message(TaskFinished(kind, request, result))
        finally:
            app.post_message(TaskEnded(task_id))
            if write_token is not None:
                app.post_message(WriteDone(write_token))
