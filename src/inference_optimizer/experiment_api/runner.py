"""Single-host experiment runner (Day 23 brief requirement).

Heavy, long-lived GPU benchmarking never runs inside FastAPI's own
event-loop thread as an in-process background task -- the brief explicitly
rules that out. Every experiment is a real child OS process
(`asyncio.create_subprocess_exec(sys.executable, "-m", "inference_optimizer",
...)`, built from `security.build_command`'s fixed argv, never a shell
string), and the API process only awaits that child's exit from a worker
task -- it never runs benchmark/backend code itself. This is the "separate
managed worker" the brief asks for, kept to a single host as instructed
(a future day would be the place to split workers across hosts, not this
day -- no speculative abstraction for that here).

Bounded job concurrency: `max_concurrent_jobs` worker tasks each pull from
one `asyncio.Queue(maxsize=max_queue_size)`; submission past that bound is
rejected (`SchedulerFullError`), never silently dropped or unboundedly
queued.

GPU exclusivity: this machine has one GPU (CLAUDE.md hardware ground
truth). Every experiment whose `gpu_exclusive` flag is true (the default
for every experiment type that starts a backend, see security.py) must
acquire a single shared `asyncio.Lock` before its subprocess starts and
release it only after that subprocess exits -- so two GPU-using
experiments can never run at the same time unless a caller explicitly
passes `gpu_exclusive=false` on both (the brief's "unless intentionally
configured" clause).
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from datetime import UTC, datetime
from pathlib import Path

from inference_optimizer.experiment_api.schemas import ExperimentRecord, ExperimentType
from inference_optimizer.experiment_api.security import (
    REPORT_GLOBS,
    build_command,
    gpu_exclusive_default,
)
from inference_optimizer.experiment_api.store import ExperimentStore
from inference_optimizer.logging import get_logger

logger = get_logger(__name__)


class SchedulerFullError(RuntimeError):
    pass


class ExperimentNotFoundError(RuntimeError):
    pass


class ExperimentNotRunningError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _find_report_path(
    experiment_type: ExperimentType, started_at: str, repo_root: Path
) -> Path | None:
    """Pick the newest file matching this experiment type's known report
    glob that was modified at or after `started_at`. Fixed-filename reports
    (load_test/batching/context_length/simulator/optimizer/reliability) are
    overwritten by each new run of that type -- correct under this
    scheduler's own GPU-exclusivity serialization of same-type experiments,
    a known limitation documented in docs/experiment_api.md, not solved
    here (no run-id-in-filename rewrite of nine already-built CLI commands
    for one day's task)."""
    pattern = REPORT_GLOBS[experiment_type]
    started = datetime.fromisoformat(started_at)
    candidates = [p for p in repo_root.glob(pattern) if p.is_file()]
    if not candidates:
        return None
    fresh = [
        p for p in candidates if datetime.fromtimestamp(p.stat().st_mtime, tz=UTC) >= started
    ]
    pool = fresh or candidates
    return max(pool, key=lambda p: p.stat().st_mtime)


class ExperimentRunner:
    def __init__(
        self,
        store: ExperimentStore,
        repo_root: Path = Path("."),
        max_concurrent_jobs: int = 1,
        max_queue_size: int = 10,
        terminate_timeout_seconds: float = 10.0,
    ) -> None:
        self.store = store
        self.repo_root = repo_root
        self.max_concurrent_jobs = max_concurrent_jobs
        self.terminate_timeout_seconds = terminate_timeout_seconds
        self._queue: asyncio.Queue[str] = asyncio.Queue(maxsize=max_queue_size)
        self._gpu_lock = asyncio.Lock()
        self._processes: dict[str, asyncio.subprocess.Process] = {}
        self._workers: list[asyncio.Task[None]] = []
        self._queued_count = 0

    def start_workers(self) -> None:
        self._workers = [
            asyncio.create_task(self._worker_loop()) for _ in range(self.max_concurrent_jobs)
        ]

    async def stop_workers(self) -> None:
        """Day 24: the container's clean-shutdown procedure for benchmark
        workers. Cancelling a worker task alone is not enough -- cancellation
        only interrupts the task's own `await process.communicate()`, it
        never touches the real child OS process, which would otherwise be
        orphaned (left running after this process exits) when `docker stop`
        sends SIGTERM. Every still-running subprocess is terminated (and,
        if it doesn't exit within `terminate_timeout_seconds`, killed) and
        its experiment marked "cancelled" in the persistent store *before*
        the worker tasks are cancelled, so no child process outlives this
        process's shutdown."""
        in_flight = list(self._processes.items())
        for _experiment_id, process in in_flight:
            with contextlib.suppress(ProcessLookupError):
                process.terminate()
        for experiment_id, process in in_flight:
            try:
                await asyncio.wait_for(process.wait(), timeout=self.terminate_timeout_seconds)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                await process.wait()
            except ProcessLookupError:
                pass  # already exited (e.g. cancelled via the API moments earlier)
            record = self.store.load(experiment_id)
            if record is not None and record.status == "running":
                self.store.save(
                    record.model_copy(
                        update={
                            "status": "cancelled",
                            "finished_at": _now(),
                            "error": "cancelled: experiment API shutting down",
                        }
                    )
                )

        for task in self._workers:
            task.cancel()
        for task in self._workers:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._workers = []

    def submit(
        self,
        experiment_type: ExperimentType,
        config_path: Path,
        label: str | None,
        gpu_exclusive: bool | None,
    ) -> ExperimentRecord:
        experiment_id = uuid.uuid4().hex[:12]
        command = build_command(experiment_type, config_path)
        record = ExperimentRecord(
            experiment_id=experiment_id,
            experiment_type=experiment_type,
            config_path=config_path,
            label=label or f"{experiment_type}-{experiment_id}",
            status="queued",
            gpu_exclusive=(
                gpu_exclusive
                if gpu_exclusive is not None
                else gpu_exclusive_default(experiment_type)
            ),
            command=command,
            created_at=_now(),
        )
        try:
            self._queue.put_nowait(experiment_id)
        except asyncio.QueueFull as exc:
            raise SchedulerFullError(
                f"Job queue is full (max_queue_size={self._queue.maxsize}); try again later."
            ) from exc
        self._queued_count += 1
        self.store.save(record)
        return record

    async def _worker_loop(self) -> None:
        while True:
            experiment_id = await self._queue.get()
            self._queued_count -= 1
            try:
                await self._run_one(experiment_id)
            except Exception:
                logger.exception("experiment_worker_failed", experiment_id=experiment_id)
            finally:
                self._queue.task_done()

    async def _run_one(self, experiment_id: str) -> None:
        record = self.store.load(experiment_id)
        if record is None:
            return
        if record.status == "cancelled":
            return  # cancelled while still queued -- never launched

        lock_context = self._gpu_lock if record.gpu_exclusive else contextlib.nullcontext()
        async with lock_context:
            record = record.model_copy(update={"status": "running", "started_at": _now()})
            self.store.save(record)

            process = await asyncio.create_subprocess_exec(
                *record.command,
                cwd=self.repo_root,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            self._processes[experiment_id] = process
            record = record.model_copy(update={"pid": process.pid})
            self.store.save(record)

            _stdout, stderr = await process.communicate()
            self._processes.pop(experiment_id, None)

            # Re-read: a cancel() request may have updated status to
            # "cancelled" while the subprocess was finishing its own
            # termination -- never overwrite that with "completed"/"failed".
            latest = self.store.load(experiment_id) or record
            if latest.status == "cancelled":
                return

            finished_at = _now()
            if process.returncode == 0:
                report_path = _find_report_path(
                    record.experiment_type,
                    record.started_at or record.created_at,
                    self.repo_root,
                )
                final = latest.model_copy(
                    update={
                        "status": "completed",
                        "finished_at": finished_at,
                        "exit_code": process.returncode,
                        "report_path": report_path,
                    }
                )
            else:
                final = latest.model_copy(
                    update={
                        "status": "failed",
                        "finished_at": finished_at,
                        "exit_code": process.returncode,
                        "error": stderr.decode("utf-8", errors="replace")[-4000:],
                    }
                )
            self.store.save(final)

    async def cancel(self, experiment_id: str) -> ExperimentRecord:
        record = self.store.load(experiment_id)
        if record is None:
            raise ExperimentNotFoundError(experiment_id)
        if record.status == "queued":
            cancelled = record.model_copy(update={"status": "cancelled", "finished_at": _now()})
            self.store.save(cancelled)
            return cancelled
        if record.status != "running":
            raise ExperimentNotRunningError(
                f"experiment {experiment_id} is {record.status!r}, not running or queued"
            )
        process = self._processes.get(experiment_id)
        if process is not None:
            process.terminate()
            try:
                await asyncio.wait_for(
                    process.wait(), timeout=self.terminate_timeout_seconds
                )
            except TimeoutError:
                process.kill()
                await process.wait()
        cancelled = record.model_copy(update={"status": "cancelled", "finished_at": _now()})
        self.store.save(cancelled)
        return cancelled
