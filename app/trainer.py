"""Continual-training core: linear softmax classifier + momentum SGD.

Design notes
------------
* One background worker executes jobs strictly one at a time.  A job is either
  a training batch or a class-table swap.  Jobs are FIFO, so a swap requested
  while a batch is being computed waits for that batch to finish.
* A ``ModelState`` object bundles the class table, the weights/biases and the
  momentum buffers.  It is replaced with a single assignment while holding
  ``_lock``; readers always observe a complete table/model pair.
* A training batch snapshots the whole model at job start and computes one
  full-batch gradient from that snapshot.  The snapshot is then updated once
  with momentum SGD.  A queued swap cannot change the parameters in between.
* A table swap is accepted only when the new class set is a superset of the
  class set that will be in effect when it runs (classes may be added and/or
  reordered, never removed or renamed).  Rows are copied by class name; rows
  for newly introduced classes start at zero for weights, biases and both
  momentum buffers.  Invalid tables are rejected and no state is touched.
* Batches submitted after a queued (valid) swap are validated against the
  *projected* class set, i.e. the set they will see when their job runs.  This
  keeps every accepted batch guaranteed to execute exactly once.
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelState:
    """An immutable-by-convention snapshot of table + parameters + momentum."""

    classes: tuple[str, ...]
    version: int
    W: np.ndarray  # (num_classes, feature_dim)
    b: np.ndarray  # (num_classes,)
    VW: np.ndarray  # (num_classes, feature_dim), momentum buffer for W
    Vb: np.ndarray  # (num_classes,), momentum buffer for b
    feature_dim: int
    # Opaque change marker: ``<server_id>:<generation>``.  The server id is
    # random per process, so markers issued before a restart never match.
    # The generation advances on every model replacement (training update or
    # an applied table swap).
    token: str = ""

    @property
    def num_classes(self) -> int:
        return len(self.classes)


@dataclass
class Job:
    id: str
    kind: str  # "train" | "swap"
    accepted_mono: float
    accepted_at: str
    payload: dict[str, Any]
    status: str = "queued"
    started_mono: float | None = None
    started_at: str | None = None
    finished_mono: float | None = None
    finished_at: str | None = None
    error: str | None = None
    info: dict[str, Any] | None = None


@dataclass(frozen=True)
class TrainerConfig:
    feature_dim: int = 6
    initial_classes: tuple[str, ...] = ("scratch", "stain", "pit", "crack")
    learning_rate: float = 0.1
    momentum: float = 0.9
    default_delay_ms: float = 800.0
    max_delay_ms: float = 30000.0
    max_classes: int = 512
    max_batch_samples: int = 2048
    max_history: int = 300


# ---------------------------------------------------------------------------
# Pure numerical functions (also directly unit-tested)
# ---------------------------------------------------------------------------


def softmax_gradients(
    X: np.ndarray,
    y: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (mean cross-entropy loss, dW, db) for one full batch.

    ``X`` is (N, D), ``y`` contains integer class indices, ``W`` is (K, D)
    and ``b`` is (K,).  The gradient is computed against exactly the supplied
    parameters; there is no incremental/per-sample update here.
    """

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    W = np.asarray(W, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    n = X.shape[0]
    if n == 0:
        raise ValueError("batch must contain at least one sample")

    z = X @ W.T + b
    z = z - np.max(z, axis=1, keepdims=True)  # numerically stable softmax
    exp_z = np.exp(z)
    probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)

    picked = probs[np.arange(n), y]
    loss = float(-np.mean(np.log(np.maximum(picked, 1e-300))))

    dZ = probs.copy()
    dZ[np.arange(n), y] -= 1.0
    dZ /= n

    dW = dZ.T @ X
    db = np.sum(dZ, axis=0)
    return loss, dW, db


def momentum_update(
    W: np.ndarray,
    b: np.ndarray,
    VW: np.ndarray,
    Vb: np.ndarray,
    dW: np.ndarray,
    db: np.ndarray,
    learning_rate: float,
    momentum: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One SGD-with-momentum step.

    ``V <- momentum * V + grad`` then ``param <- param - lr * V``.
    All values are computed from the parameters/gradients passed in.
    """

    new_VW = momentum * VW + dW
    new_Vb = momentum * Vb + db
    new_W = W - learning_rate * new_VW
    new_b = b - learning_rate * new_Vb
    return new_W, new_b, new_VW, new_Vb


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _ms(seconds: float) -> float:
    return round(float(seconds) * 1000.0, 3)


def _r(value: float, digits: int = 8) -> float:
    return round(float(value), digits)


# ---------------------------------------------------------------------------
# Model-reading cache
# ---------------------------------------------------------------------------


class _ReadingCache:
    """Single-entry, single-flight cache of the *expensive* model reading.

    The reading is the JSON-ready part of the state that requires walking
    every parameter array (weight/momentum matrices, biases, norms): it is
    comparatively expensive to compute and large to transmit, while the
    queue/job sections are cheap and change much more often.

    Invariants
    ----------
    * At most one entry is retained, keyed by the model change marker
      (``token``).  When the model is replaced the stale entry is dropped and
      replaced, so the cache never grows with the number of training rounds.
    * Concurrent requests for the same token share exactly one generated
      reading: the first request becomes the producer, the rest wait on a
      condition and reuse the result.
    * Generation happens outside the trainer's main lock, so training and
      table swaps remain acceptable and take effect while a reading is being
      built.  If the model changes during generation, the producer simply
      discards its work and the caller retries against the new model.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._token: str | None = None
        self._reading: dict[str, Any] | None = None
        self._inflight: bool = False
        self._failed: Exception | None = None

    def take(self, token: str) -> tuple[str, dict[str, Any] | None, bool]:
        """Return ``(status, reading, should_produce)`` for ``token``.

        ``status`` is ``"hit"`` with a ready reading, ``"wait"`` when another
        thread is producing the reading for this token, or ``"produce"`` when
        the caller must generate it (the caller then owns production and must
        call :meth:`publish` exactly once).
        """

        with self._cond:
            if self._token == token and self._reading is not None:
                return "hit", self._reading, False
            if self._token == token and self._inflight:
                return "wait", None, False
            # Stale or first request for this token: this thread produces.
            self._token = token
            self._reading = None
            self._inflight = True
            self._failed = None
            self._cond.notify_all()
            return "produce", None, True

    def wait_for(self, token: str) -> tuple[str, dict[str, Any] | None]:
        """Block until a reading for ``token`` is ready, then return it.

        Returns ``("hit", reading)``, ``("evicted", None)`` if production for
        this token was superseded by a newer model before it finished, or
        ``("failed", None)`` if the producer raised; callers retry in both
        non-hit cases.
        """

        with self._cond:
            while (
                self._token == token
                and self._inflight
                and self._reading is None
                and self._failed is None
            ):
                self._cond.wait(timeout=1.0)
            if self._token == token and self._reading is not None:
                return "hit", self._reading
            if self._token == token and self._failed is not None:
                # Let the next request for this token retry production.
                self._inflight = False
                self._failed = None
                return "failed", None
            return "evicted", None

    def publish(self, token: str, reading: dict[str, Any]) -> None:
        with self._cond:
            if self._token != token:
                # A newer model already superseded this generation; drop the
                # work rather than caching a stale reading.
                return
            self._reading = reading
            self._inflight = False
            self._failed = None
            self._cond.notify_all()

    def fail(self, token: str, exc: Exception) -> None:
        with self._cond:
            if self._token != token:
                return
            self._failed = exc
            self._inflight = False
            self._cond.notify_all()

    def clear(self) -> None:
        """Drop any cached reading (used when the model is replaced)."""

        with self._cond:
            self._token = None
            self._reading = None
            self._inflight = False
            self._failed = None
            self._cond.notify_all()


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class Trainer:
    """Serialized training worker with an atomically swappable class table."""

    def __init__(self, config: TrainerConfig | None = None, start_worker: bool = True):
        self.config = config or TrainerConfig()
        self._lock = threading.RLock()
        self._queue: queue.Queue[Job | None] = queue.Queue()

        # Random per-process identity: combined with the model generation it
        # forms the change marker, and guarantees markers die with the process.
        self._server_id = uuid.uuid4().hex
        self._generation = 0
        self._reading_cache = _ReadingCache()

        classes = self._validate_table_static(self.config.initial_classes)
        k = len(classes)
        d = int(self.config.feature_dim)
        if k < 1:
            raise ValueError("initial class table must not be empty")
        if d < 1:
            raise ValueError("feature_dim must be positive")

        self._model = ModelState(
            classes=tuple(classes),
            version=1,
            W=np.zeros((k, d), dtype=np.float64),
            b=np.zeros((k,), dtype=np.float64),
            VW=np.zeros((k, d), dtype=np.float64),
            Vb=np.zeros((k,), dtype=np.float64),
            feature_dim=d,
            token=self._next_token(),
        )

        # Projection of the class set that pending jobs will see.  The set can
        # only grow, making the projection deterministic.
        self._projected_classes: tuple[str, ...] = self._model.classes
        self._projected_version: int = self._model.version

        self._batch_counter = 0
        self._swap_counter = 0
        self._jobs: dict[str, dict[str, Any]] = {}
        self._batches: list[dict[str, Any]] = []
        self._swaps: list[dict[str, Any]] = []
        self._pending: list[str] = []
        self._current_job_id: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._update_count = 0

        if start_worker:
            self.start()

    # -- lifecycle ---------------------------------------------------------

    def _next_token(self) -> str:
        """Advance the model generation and return its change marker.

        Caller holds ``_lock``.  The random server prefix makes every marker
        unique to this process, so markers held by clients before a restart
        can never match after it.
        """

        self._generation += 1
        return f"{self._server_id}:{self._generation}"

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._worker_loop, name="trainer-worker", daemon=True
            )
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            # Wake the worker if it is blocked on an empty queue.
            try:
                self._queue.put_nowait(None)
            except queue.Full:  # pragma: no cover - unbounded queue
                pass
            t.join(timeout=timeout)

    # -- static validation -------------------------------------------------

    @staticmethod
    def _validate_table_static(classes: Sequence[Any]) -> tuple[str, ...]:
        if not isinstance(classes, (list, tuple)):
            raise ValueError("class table must be a list of class names")
        names: list[str] = []
        for item in classes:
            if not isinstance(item, str):
                raise ValueError("class names must be strings")
            name = item.strip()
            if not name:
                raise ValueError("class names must not be empty")
            names.append(name)
        if not names:
            raise ValueError("class table must not be empty")
        seen: set[str] = set()
        dupes: set[str] = set()
        for name in names:
            if name in seen:
                dupes.add(name)
            seen.add(name)
        if dupes:
            raise ValueError(
                "duplicate class name(s): " + ", ".join(sorted(dupes))
            )
        return tuple(names)

    def _validate_table_against(
        self, classes: tuple[str, ...], base: tuple[str, ...]
    ) -> None:
        """Raise if ``classes`` is not base + additions, possibly reordered."""

        if not set(base).issubset(set(classes)):
            removed = sorted(set(base) - set(classes))
            raise ValueError(
                "class table may only add classes or reorder them; "
                "removed/renamed class(es): " + ", ".join(removed)
            )
        if len(classes) > self.config.max_classes:
            raise ValueError(
                f"class table exceeds max_classes={self.config.max_classes}"
            )

    # -- submission --------------------------------------------------------

    def submit_batch(
        self,
        features: Sequence[Sequence[float]],
        labels: Sequence[str],
        delay_ms: float | None = None,
        note: str | None = None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Validate and enqueue one training batch.

        Returns ``(job_info, error)``.  ``job_info`` is the live job record
        inside the trainer; only plain values should be copied from it.
        """

        d = self._model.feature_dim
        try:
            X = np.asarray(features, dtype=np.float64)
        except (TypeError, ValueError):
            return None, "features must be a rectangular numeric matrix"
        if X.ndim != 2:
            return None, f"features must be a 2-D array with {d} columns"
        if X.shape[1] != d:
            return None, (
                f"feature dimension mismatch: expected {d}, got {X.shape[1]}"
            )
        if X.shape[0] < 1:
            return None, "batch must contain at least one sample"
        if X.shape[0] > self.config.max_batch_samples:
            return None, (
                f"batch exceeds max_batch_samples={self.config.max_batch_samples}"
            )
        if not np.all(np.isfinite(X)):
            return None, "features contain NaN or infinity"

        if not isinstance(labels, (list, tuple)):
            return None, "labels must be a list of class names"
        if len(labels) != X.shape[0]:
            return None, (
                f"labels length {len(labels)} does not match "
                f"sample count {X.shape[0]}"
            )
        clean_labels: list[str] = []
        for item in labels:
            if not isinstance(item, str):
                return None, "labels must be strings"
            name = item.strip()
            if not name:
                return None, "labels must not be empty"
            clean_labels.append(name)

        if delay_ms is not None:
            try:
                delay = float(delay_ms)
            except (TypeError, ValueError):
                return None, "delay_ms must be a number"
            if not np.isfinite(delay) or delay < 0:
                return None, "delay_ms must be a finite non-negative number"
            if delay > self.config.max_delay_ms:
                return None, (
                    f"delay_ms exceeds max_delay_ms={self.config.max_delay_ms}"
                )
        else:
            delay = None

        with self._lock:
            allowed = self._projected_classes
            unknown = [name for name in clean_labels if name not in allowed]
            if unknown:
                sample = ", ".join(sorted(set(unknown))[:5])
                return None, (
                    "unknown label(s) not in the current/projected class "
                    f"table: {sample}"
                )
            self._batch_counter += 1
            job_id = f"b-{self._batch_counter}"
            now_mono = time.monotonic()
            now_iso = _iso_now()
            info: dict[str, Any] = {
                "id": job_id,
                "kind": "batch",
                "status": "queued",
                "accepted_at": now_iso,
                "accepted_mono": now_mono,
                "queued_at_start": False,
                "started_at": None,
                "finished_at": None,
                "table_version": None,
                "table_classes": None,
                "n_samples": int(X.shape[0]),
                "label_counts": {
                    name: int(clean_labels.count(name))
                    for name in sorted(set(clean_labels))
                },
                "labels": list(clean_labels),
                "note": note,
                "delay_ms_requested": delay,
                "delay_ms": None,
                "queue_wait_ms": None,
                "train_ms": None,
                "compute_ms": None,
                "loss": None,
                "grad_norm": None,
                "error": None,
                "projected_table_version": self._projected_version,
                "classes_in_effect_at_accept": list(allowed),
            }
            job = Job(
                id=job_id,
                kind="train",
                accepted_mono=now_mono,
                accepted_at=now_iso,
                payload={
                    "X": X,
                    "labels": clean_labels,
                    "delay_ms": delay,
                },
                info=info,
            )
            self._jobs[job_id] = info
            self._batches.append(info)
            self._pending.append(job_id)
            self._queue.put(job)
            self._trim_history()
            ahead = len(self._pending) - 1 + (1 if self._current_job_id else 0)
            info["queue_position"] = ahead
            return info, None

    def submit_swap(
        self, classes: Sequence[Any]
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Validate and enqueue a class-table swap.

        Invalid tables are rejected immediately: a record is kept for the UI,
        but neither the table nor the model is changed.
        """

        try:
            new_classes = self._validate_table_static(classes)
        except ValueError as exc:
            with self._lock:
                info = self._record_rejected_swap(str(exc), classes)
            return info, str(exc)

        with self._lock:
            self._swap_counter += 1
            swap_id = f"s-{self._swap_counter}"
            try:
                self._validate_table_against(new_classes, self._projected_classes)
            except ValueError as exc:
                info = self._record_rejected_swap(
                    str(exc), classes, swap_id=swap_id
                )
                return info, str(exc)

            now_mono = time.monotonic()
            now_iso = _iso_now()
            old_projected = self._projected_classes
            added = [c for c in new_classes if c not in set(old_projected)]
            reordered = (
                set(old_projected) == set(new_classes)
                and old_projected != new_classes
            )
            info = {
                "id": swap_id,
                "kind": "swap",
                "status": "queued",
                "accepted_at": now_iso,
                "accepted_mono": now_mono,
                "started_at": None,
                "finished_at": None,
                "requested_classes": list(new_classes),
                "previous_classes": list(old_projected),
                "old_version": None,
                "new_version": None,
                "added_classes": added,
                "reordered": reordered,
                "queue_wait_ms": None,
                "apply_ms": None,
                "swap_ms": None,
                "error": None,
                "projected_table_version": self._projected_version + 1,
                "model_unchanged": False,
            }
            job = Job(
                id=swap_id,
                kind="swap",
                accepted_mono=now_mono,
                accepted_at=now_iso,
                payload={"classes": new_classes},
                info=info,
            )
            self._projected_classes = new_classes
            self._projected_version += 1
            self._jobs[swap_id] = info
            self._swaps.append(info)
            self._pending.append(swap_id)
            self._queue.put(job)
            self._trim_history()
            info["queue_position"] = (
                len(self._pending) - 1 + (1 if self._current_job_id else 0)
            )
            return info, None

    def _record_rejected_swap(
        self,
        error: str,
        classes: Any,
        swap_id: str | None = None,
    ) -> dict[str, Any]:
        """Record an immediately rejected swap.  Caller holds ``_lock``."""

        if swap_id is None:
            self._swap_counter += 1
            swap_id = f"s-{self._swap_counter}"
        now_iso = _iso_now()
        try:
            requested = (
                [str(c) for c in classes]
                if isinstance(classes, (list, tuple))
                else []
            )
        except Exception:  # pragma: no cover - defensive
            requested = []
        info = {
            "id": swap_id,
            "kind": "swap",
            "status": "rejected",
            "accepted_at": now_iso,
            "accepted_mono": time.monotonic(),
            "started_at": None,
            "finished_at": now_iso,
            "requested_classes": requested,
            "previous_classes": list(self._projected_classes),
            "old_version": self._model.version,
            "new_version": None,
            "added_classes": [],
            "reordered": False,
            "queue_wait_ms": 0.0,
            "apply_ms": 0.0,
            "swap_ms": 0.0,
            "error": error,
            "projected_table_version": self._projected_version,
            "model_unchanged": True,
        }
        self._jobs[swap_id] = info
        self._swaps.append(info)
        self._trim_history()
        return info

    # -- worker -------------------------------------------------------------

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if job is None:
                self._queue.task_done()
                break
            try:
                with self._lock:
                    if job.status != "queued":
                        # Defensive guard: a job is never executed twice.
                        continue
                    job.status = "running"
                    job.started_mono = time.monotonic()
                    job.started_at = _iso_now()
                    if job.info is not None:
                        job.info["status"] = "running"
                        job.info["started_at"] = job.started_at
                    self._current_job_id = job.id
                    if job.id in self._pending:
                        self._pending.remove(job.id)
                if job.kind == "train":
                    self._execute_train(job)
                else:
                    self._execute_swap(job)
            except Exception as exc:  # keep the worker alive
                with self._lock:
                    job.status = "failed"
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.finished_mono = time.monotonic()
                    job.finished_at = _iso_now()
                    if job.info is not None:
                        job.info["status"] = "failed"
                        job.info["error"] = job.error
                        job.info["finished_at"] = job.finished_at
                    self._current_job_id = None
                    self._notify()
            finally:
                self._queue.task_done()

    def _execute_train(self, job: Job) -> None:
        X: np.ndarray = job.payload["X"]
        labels: list[str] = job.payload["labels"]

        with self._lock:
            state = self._model  # the complete model in effect at job start
            missing = [name for name in labels if name not in state.classes]
            if missing:
                raise RuntimeError(
                    "batch label(s) absent from the in-effect table: "
                    + ", ".join(sorted(set(missing)))
                )
            index_by_name = {name: i for i, name in enumerate(state.classes)}
            y = np.asarray([index_by_name[name] for name in labels], dtype=np.int64)
            delay = (
                job.payload["delay_ms"]
                if job.payload["delay_ms"] is not None
                else self.config.default_delay_ms
            )
            info = job.info or {}
            info["table_version"] = state.version
            info["table_classes"] = list(state.classes)
            job.payload["_snapshot"] = state
            job.payload["_y"] = y

        # Simulated computation latency.  This deliberately happens after the
        # snapshot and before the update, so a swap requested now cannot change
        # the model used for this batch.
        if delay > 0:
            time.sleep(float(delay) / 1000.0)

        compute_started = time.monotonic()
        loss, dW, db = softmax_gradients(X, y, state.W, state.b)
        compute_ms = _ms(time.monotonic() - compute_started)
        grad_norm = float(np.linalg.norm(dW) + np.linalg.norm(db))

        with self._lock:
            # The worker is the only mutator; this check documents/enforces the
            # "gradient from the pre-update full model" invariant.
            if self._model is not state:
                raise RuntimeError(
                    "model changed while a training batch was in flight"
                )
            new_W, new_b, new_VW, new_Vb = momentum_update(
                state.W,
                state.b,
                state.VW,
                state.Vb,
                dW,
                db,
                self.config.learning_rate,
                self.config.momentum,
            )
            # Single atomic replacement of table + parameters + momentum.
            self._model = ModelState(
                classes=state.classes,
                version=state.version,
                W=new_W,
                b=new_b,
                VW=new_VW,
                Vb=new_Vb,
                feature_dim=state.feature_dim,
                token=self._next_token(),
            )
            # The previous reading no longer describes any in-effect model.
            self._reading_cache.clear()
            self._update_count += 1

            job.status = "done"
            job.finished_mono = time.monotonic()
            job.finished_at = _iso_now()
            info = job.info or {}
            info["status"] = "done"
            info["finished_at"] = job.finished_at
            info["delay_ms"] = round(float(delay), 3)
            info["queue_wait_ms"] = _ms(job.started_mono - job.accepted_mono)
            info["train_ms"] = _ms(job.finished_mono - job.started_mono)
            info["compute_ms"] = compute_ms
            info["loss"] = _r(loss, 10)
            info["grad_norm"] = _r(grad_norm, 10)
            self._current_job_id = None
            self._notify()

    def _execute_swap(self, job: Job) -> None:
        new_classes: tuple[str, ...] = job.payload["classes"]
        apply_started = time.monotonic()
        with self._lock:
            state = self._model
            info = job.info or {}
            try:
                # Re-validate against the actual model in effect at this moment.
                # Because the queue is FIFO and sets only grow, this must pass
                # for a swap accepted at submission time.
                self._validate_table_against(new_classes, state.classes)
            except ValueError as exc:
                info["status"] = "rejected"
                info["error"] = str(exc)
                info["old_version"] = state.version
                info["new_version"] = None
                info["model_unchanged"] = True
                info["queue_wait_ms"] = _ms(
                    job.started_mono - job.accepted_mono
                )
                info["apply_ms"] = _ms(time.monotonic() - apply_started)
                info["swap_ms"] = _ms(time.monotonic() - job.started_mono)
                job.status = "rejected"
                job.error = str(exc)
                job.finished_mono = time.monotonic()
                job.finished_at = _iso_now()
                info["finished_at"] = job.finished_at
                self._current_job_id = None
                self._notify()
                return

            old_by_name = {name: i for i, name in enumerate(state.classes)}
            k = len(new_classes)
            d = state.feature_dim
            new_W = np.zeros((k, d), dtype=np.float64)
            new_b = np.zeros((k,), dtype=np.float64)
            new_VW = np.zeros((k, d), dtype=np.float64)
            new_Vb = np.zeros((k,), dtype=np.float64)
            for j, name in enumerate(new_classes):
                old_i = old_by_name.get(name)
                if old_i is not None:
                    new_W[j] = state.W[old_i]
                    new_b[j] = state.b[old_i]
                    new_VW[j] = state.VW[old_i]
                    new_Vb[j] = state.Vb[old_i]
                # New classes remain exactly zero in all four arrays.

            added = [c for c in new_classes if c not in old_by_name]
            reordered = (
                set(state.classes) == set(new_classes)
                and state.classes != new_classes
            )
            new_version = state.version + 1
            # Atomic switch of both class table and model state.
            self._model = ModelState(
                classes=new_classes,
                version=new_version,
                W=new_W,
                b=new_b,
                VW=new_VW,
                Vb=new_Vb,
                feature_dim=d,
                token=self._next_token(),
            )
            self._reading_cache.clear()
            job.status = "done"
            job.finished_mono = time.monotonic()
            job.finished_at = _iso_now()
            info["status"] = "done"
            info["finished_at"] = job.finished_at
            info["old_version"] = state.version
            info["new_version"] = new_version
            info["requested_classes"] = list(new_classes)
            info["previous_classes"] = list(state.classes)
            info["added_classes"] = added
            info["reordered"] = reordered
            info["queue_wait_ms"] = _ms(job.started_mono - job.accepted_mono)
            info["apply_ms"] = _ms(time.monotonic() - apply_started)
            info["swap_ms"] = _ms(job.finished_mono - job.started_mono)
            info["model_unchanged"] = False
            self._current_job_id = None
            self._notify()

    # -- waiting / introspection -------------------------------------------

    def _notify(self) -> None:
        # Placeholder for condition-variable notification; polling helpers
        # below use short sleeps for simplicity and test determinism.
        pass

    def is_idle(self) -> bool:
        with self._lock:
            return self._current_job_id is None and not self._pending

    def wait_for_job(self, job_id: str, timeout: float = 60.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                info = self._jobs.get(job_id)
                if info is not None and info["status"] in (
                    "done",
                    "rejected",
                    "failed",
                ):
                    return self._copy_info(info)
                if time.monotonic() >= deadline:
                    return self._copy_info(info) if info else {
                        "id": job_id,
                        "status": "unknown",
                    }
            time.sleep(0.01)

    def wait_until_idle(self, timeout: float = 60.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.is_idle():
                return True
            time.sleep(0.01)
        return self.is_idle()

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            info = self._jobs.get(job_id)
            return self._copy_info(info) if info else None

    def state_snapshot(
        self, client_token: str | None = None
    ) -> dict[str, Any]:
        """Return a state snapshot, optionally short-circuiting the model read.

        When ``client_token`` matches the change marker of the model currently
        in effect, the caller already holds that model's parameters, so the
        expensive reading (matrices/norms) is neither recomputed nor
        transmitted: only queue/job/status fields are returned, freshly
        captured under the lock.  Any mismatch -- including every marker
        issued before a process restart -- yields a complete snapshot in the
        original format, whose parameters and job statuses were captured at
        the same instant.
        """

        # Cheap path: the model the client already holds is still in effect.
        # Only the lightweight, frequently changing sections are built; no
        # parameter array is read and no norm is computed.
        with self._lock:
            current = self._model
            if client_token is not None and client_token == current.token:
                view = self._capture_view_locked()
                view["model_reused"] = True
                view["model_token"] = current.token
                return view

        # Expensive path: share one reading per model generation between all
        # concurrent requests, and retry if the model moves underneath us.
        while True:
            with self._lock:
                state = self._model
                token = state.token
                view = self._capture_view_locked()

            status, reading, should_produce = self._reading_cache.take(token)
            if status == "wait":
                waited, cached = self._reading_cache.wait_for(token)
                if waited == "hit" and cached is not None:
                    reading = cached
                else:
                    # Evicted by a newer model (or a producer failure): retry
                    # against whatever model is in effect now.
                    continue
            elif should_produce:
                try:
                    reading = self._build_model_reading(state)
                    self._reading_cache.publish(token, reading)
                except Exception as exc:
                    self._reading_cache.fail(token, exc)
                    raise

            # Re-check under the lock: parameters and job statuses must
            # describe the same instant.  If the model was replaced while the
            # reading was generated, discard this view and loop; the cache
            # entry for the newer model may already be warm.
            with self._lock:
                if self._model is not state:
                    continue
                fresh_view = self._capture_view_locked()
            fresh_view["model"] = reading
            fresh_view["model_reused"] = False
            fresh_view["model_token"] = token
            return fresh_view

    def _build_model_reading(self, state: ModelState) -> dict[str, Any]:
        """Build the expensive, JSON-ready reading of one immutable model.

        The model object is immutable by convention and this method only
        reads it, so it safely runs without the trainer lock: training and
        swap jobs keep being accepted and applied meanwhile.
        """

        classes = list(state.classes)
        W = state.W
        b = state.b
        VW = state.VW
        Vb = state.Vb
        class_rows = []
        for i, name in enumerate(classes):
            weights = [_r(v, 10) for v in W[i].tolist()]
            mweights = [_r(v, 10) for v in VW[i].tolist()]
            class_rows.append(
                {
                    "index": i,
                    "name": name,
                    "bias": _r(b[i], 10),
                    "momentum_bias": _r(Vb[i], 10),
                    "weights": weights,
                    "momentum_weights": mweights,
                    "weight_norm": _r(float(np.linalg.norm(W[i])), 10),
                    "momentum_norm": _r(float(np.linalg.norm(VW[i])), 10),
                    "weight_sum": _r(float(np.sum(W[i])), 10),
                }
            )
        return {
            "token": state.token,
            "feature_dim": state.feature_dim,
            "num_classes": len(classes),
            "classes": classes,
            "version": state.version,
            "learning_rate": self.config.learning_rate,
            "momentum": self.config.momentum,
            "update_rule": (
                "V = momentum*V + grad; "
                "param = param - learning_rate*V"
            ),
            "weight_matrix": [
                [_r(v, 10) for v in row] for row in W.tolist()
            ],
            "momentum_matrix": [
                [_r(v, 10) for v in row] for row in VW.tolist()
            ],
            "bias_vector": [_r(v, 10) for v in b.tolist()],
            "momentum_bias_vector": [_r(v, 10) for v in Vb.tolist()],
            "class_rows": class_rows,
        }

    def _capture_view_locked(self) -> dict[str, Any]:
        """Capture every cheap/non-parameter section while holding ``_lock``.

        All job records, queue state and counters are copied here, so the
        returned view is coherent with the model observed by the caller at
        the same lock acquisition.
        """

        batches = [self._copy_info(i) for i in self._batches]
        swaps = [self._copy_info(i) for i in self._swaps]
        pending = []
        for jid in self._pending:
            info = self._jobs.get(jid)
            if info is not None:
                pending.append(
                    {
                        "id": info["id"],
                        "kind": info["kind"],
                        "status": info["status"],
                        "accepted_at": info["accepted_at"],
                    }
                )
        current = None
        if self._current_job_id is not None:
            info = self._jobs.get(self._current_job_id)
            if info is not None:
                current = {
                    "id": info["id"],
                    "kind": info["kind"],
                    "status": info["status"],
                    "started_at": info["started_at"],
                }

        return {
            "ok": True,
            "server_time": _iso_now(),
            "settings": {
                "default_delay_ms": self.config.default_delay_ms,
                "max_delay_ms": self.config.max_delay_ms,
                "max_classes": self.config.max_classes,
                "max_batch_samples": self.config.max_batch_samples,
            },
            "worker": {
                "idle": self._current_job_id is None and not self._pending,
                "busy": self._current_job_id is not None,
                "current_job": current,
                "pending_count": len(self._pending),
                "pending_jobs": pending,
            },
            "projection": {
                "classes": list(self._projected_classes),
                "version": self._projected_version,
            },
            "stats": {
                "batches_submitted": len(self._batches),
                "param_updates_applied": self._update_count,
                "swaps_submitted": len(self._swaps),
                "swaps_applied": sum(
                    1 for s in self._swaps if s["status"] == "done"
                ),
                "swaps_rejected": sum(
                    1 for s in self._swaps if s["status"] == "rejected"
                ),
            },
            "batches": batches,
            "swaps": swaps,
            "latest_batch": batches[-1] if batches else None,
            "latest_swap": swaps[-1] if swaps else None,
        }

    def _copy_info(self, info: dict[str, Any]) -> dict[str, Any]:
        """Return a JSON-safe shallow/deep-enough copy while holding the lock."""

        out: dict[str, Any] = {}
        for key, value in info.items():
            if isinstance(value, list):
                out[key] = list(value)
            elif isinstance(value, dict):
                out[key] = dict(value)
            else:
                out[key] = value
        return out

    def _trim_history(self) -> None:
        max_h = int(self.config.max_history)
        while len(self._batches) > max_h:
            old = self._batches.pop(0)
            self._jobs.pop(old["id"], None)
        while len(self._swaps) > max_h:
            old = self._swaps.pop(0)
            self._jobs.pop(old["id"], None)
