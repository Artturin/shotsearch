"""Background work: thread pools, and tasks that report back through Qt signals.

The core knows nothing about Qt. A `Task` calls a core function on a pool
thread and turns its return value, exception and progress callback into
signals, which Qt delivers to slots on the GUI thread (queued connections).
"""
from __future__ import annotations

import itertools
from collections.abc import Callable

from PySide6.QtCore import QObject, QRunnable, QThread, QThreadPool, Signal, Slot

from shotsearch.core import ModelManager, ModelStatus, ProgressEvent


class TaskSignals(QObject):
    """Every signal starts with the request id the task was created with, so a slot
    can drop results that a newer request has overtaken."""
    finished = Signal(int, object)   # request id, the function's return value
    failed = Signal(int, object)     # request id, the exception
    progress = Signal(int, object)   # request id, shotsearch.core.ProgressEvent
    done = Signal(int)               # task key; always emitted, after the others


class Task(QRunnable):
    """Runs `fn()` on a pool thread. With `with_progress`, calls `fn(progress=...)` and
    forwards the core's progress events as the `progress` signal."""

    _keys = itertools.count(1)

    def __init__(self, request_id: int, fn: Callable, *, with_progress: bool = False):
        super().__init__()
        self.setAutoDelete(False)  # the TaskRunner keeps the Python object alive until `done`
        self.key = next(Task._keys)
        self.request_id = request_id
        self.signals = TaskSignals()
        self.pool: QThreadPool | None = None  # the pool it was submitted to
        self._fn = fn
        self._with_progress = with_progress

    def run(self):
        try:
            result = self._fn(progress=self._report) if self._with_progress else self._fn()
        except Exception as e:  # noqa: BLE001 - reported to the GUI thread, which decides
            self.signals.failed.emit(self.request_id, e)
        else:
            self.signals.finished.emit(self.request_id, result)
        finally:
            self.signals.done.emit(self.key)

    def _report(self, event: ProgressEvent):
        self.signals.progress.emit(self.request_id, event)


class TaskRunner(QObject):
    """The application's thread pools.

    read_pool   searches, lookups, previews, dry-run previews (each thread: own read-only connection)
    write_pool  one thread: everything that writes to the index runs here, one at a time
    thumb_pool  thumbnail decoding, kept apart so it cannot delay a search
    """

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.read_pool = self._pool(4)
        self.write_pool = self._pool(1)
        self.thumb_pool = self._pool(max(2, min(6, QThread.idealThreadCount() // 2)))
        self._active: dict[int, Task] = {}
        self._retiring: list[tuple[set[int], Callable[[], None]]] = []  # (keys still running, then call)
        self._closed = False

    def _pool(self, threads: int) -> QThreadPool:
        pool = QThreadPool(self)
        pool.setMaxThreadCount(threads)
        pool.setExpiryTimeout(-1)  # keep threads, and with them their SQLite connections
        return pool

    @property
    def pools(self) -> tuple[QThreadPool, QThreadPool, QThreadPool]:
        return self.read_pool, self.write_pool, self.thumb_pool

    @property
    def active_count(self) -> int:
        return len(self._active)

    def submit(self, task: Task, pool: QThreadPool, priority: int = 0) -> bool:
        """Queue a task; connect to its signals first. False (and nothing runs) after shutdown."""
        if self._closed:
            return False
        self._active[task.key] = task
        task.pool = pool
        task.signals.done.connect(self.on_task_done)
        pool.start(task, priority)
        return True

    @Slot(int)
    def on_task_done(self, key: int):
        self._active.pop(key, None)
        for entry in list(self._retiring):
            keys, on_done = entry
            keys.discard(key)
            if not keys:
                self._retiring.remove(entry)
                on_done()

    def retire(self, on_done: Callable[[], None] | None = None):
        """Everything submitted so far is for an index the window no longer uses (it switched
        profile). Drop the reads that have not started, and call `on_done` on this thread once the
        rest has finished, e.g. to close that index. Does not wait: a model load cannot be cancelled
        and takes seconds, minutes when it is downloaded. Cancel long operations first. Results that
        arrive meanwhile are the callers' to drop (by request id).

        Queued writes still run: one is something the user asked for (an Apply in a dialog, which
        closing the dialog doesn't undo), and dropping it lost the change without a word. Cancelled
        first, an index run or a re-embed returns at once. The write pool's single thread still runs
        writes one at a time: new ones queue behind these."""
        running = set()
        for key, task in list(self._active.items()):
            if task.pool is not self.write_pool and task.pool is not None and task.pool.tryTake(task):
                # a read that has not started: it never runs
                del self._active[key]
            else:
                running.add(key)
        if not running:
            if on_done is not None:
                on_done()
        elif on_done is not None:
            self._retiring.append((running, on_done))

    def shutdown(self, timeout_ms: int = -1) -> bool:
        """Drop queued reads and wait for the rest, queued writes included (see `retire`).
        Cancel long operations first.

        Returns False if a pool was still busy after `timeout_ms` (-1: wait as long as it takes).
        """
        self._closed = True
        self._retiring.clear()  # the caller closes what is left
        for pool in (self.read_pool, self.thumb_pool):
            pool.clear()
        drained = True
        for pool in self.pools:  # every pool, also after one of them timed out
            drained = pool.waitForDone(timeout_ms) and drained
        if drained:
            self._active.clear()
        return drained


class ModelStatusBridge(QObject):
    """Re-emits the ModelManager's status callback (any thread) as a Qt signal."""
    changed = Signal(object)  # shotsearch.core.ModelStatus

    def __init__(self, models: ModelManager, parent: QObject | None = None):
        super().__init__(parent)
        self._models = models
        self._unsubscribe = models.subscribe(self._on_status)

    def _on_status(self, status: ModelStatus):
        self.changed.emit(status)

    def current(self) -> ModelStatus:
        return self._models.status

    def stop(self):
        self._unsubscribe()
