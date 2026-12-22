"""Concurrent insert runner with configurable executor backend.

Replaces SerialInsertRunner for faster data loading in performance cases.

Auto-detects thread-unsafe DBs via VectorDB.thread_safe and
falls back to single-worker mode.
"""

from __future__ import annotations

import concurrent.futures
import logging
import multiprocessing as mp
import threading
import time
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np

from vectordb_bench.backend.filter import Filter, FilterOp, non_filter
from vectordb_bench.backend.utils import kill_proc_tree, time_it, timeout
from vectordb_bench.backend.workload import WorkloadKind

from ... import config
from ...models import LoadTimeoutError, PerformanceTimeoutError
from .executor import AsyncExecutor, ThreadExecutor

if TYPE_CHECKING:
    from vectordb_bench.backend.clients import api
    from vectordb_bench.backend.dataset import DatasetManager, FtsDatasetManager

    from .executor import TaskExecutor

log = logging.getLogger(__name__)
DEFAULT_INSERT_BATCH_SIZE = config.DEFAULT_INSERT_BATCH_SIZE
TENANT_GROUP_WINDOW_TARGET_BYTES = 4 * 1024 * 1024 * 1024
TENANT_GROUP_READ_BATCH_MIN = 50_000


class ExecutorBackend(StrEnum):
    THREADING = "threading"
    ASYNC = "async"


class ConcurrentInsertRunner:
    """Concurrent insert runner with pluggable executor backend.

    Thread-safety: If db.thread_safe is False, max_workers is clamped to 1
    so the single worker thread uses self.db directly (no deepcopy needed).

    Args:
        db: VectorDB instance.
        dataset: DatasetManager for batch iteration.
        normalize: Whether to L2-normalize embeddings.
        filters: Filter configuration.
        timeout: Timeout in seconds for the overall operation.
        max_workers: Number of concurrent workers (default: min(cpu_count, 4)).
        backend: Executor backend to use ('threading' or 'async').
    """

    def __init__(
        self,
        db: api.VectorDB,
        dataset: DatasetManager,
        normalize: bool,
        filters: Filter = non_filter,
        timeout: float | None = None,
        max_workers: int | None = None,
        backend: ExecutorBackend = ExecutorBackend.THREADING,
        batch_size: int = DEFAULT_INSERT_BATCH_SIZE,
        duration: float | None = None,
        with_scalar_labels: bool = False,
        tenant_case=None,  # noqa: ANN001
        workload_kind: WorkloadKind = WorkloadKind.VECTOR,
    ):
        if batch_size <= 0:
            msg = f"insert batch size must be greater than 0, got {batch_size}"
            raise ValueError(msg)
        self.timeout = timeout if isinstance(timeout, int | float) else None
        self.dataset: DatasetManager | FtsDatasetManager = dataset
        self.db = db
        self.normalize = normalize
        self.filters = filters
        self.backend = backend
        self.batch_size = batch_size
        self.duration = duration if isinstance(duration, int | float) else None
        self.with_scalar_labels = with_scalar_labels
        self.tenant_case = tenant_case
        self.workload_kind = workload_kind
        self._prefetched_fts_batch = None

        effective_workers = max_workers or min(mp.cpu_count(), 4)
        if not db.thread_safe:
            log.info(f"DB {db.name} is not thread-safe, falling back to max_workers=1")
            effective_workers = 1
        self.max_workers = effective_workers
        assert db.thread_safe or self.max_workers == 1, (
            "Non-thread-safe DBs must use max_workers=1 — "
            "_get_thread_db() relies on this to avoid concurrent access to self.db"
        )

    def __getstate__(self):
        """Exclude unpicklable thread-local state for ProcessPoolExecutor(spawn)."""
        state = self.__dict__.copy()
        state.pop("_iter_lock", None)
        state.pop("_dataset_iter", None)
        state.pop("_stop_event", None)
        return state

    def _create_executor(self) -> TaskExecutor:
        if self.backend == ExecutorBackend.ASYNC:
            return AsyncExecutor(max_workers=self.max_workers)
        return ThreadExecutor(max_workers=self.max_workers)

    def _get_thread_db(self) -> api.VectorDB:
        """Return self.db.

        All workers share the connection opened by task()'s `with self.db.init()`.
        Thread-safe DBs share it across multiple workers. Non-thread-safe DBs are
        clamped to max_workers=1, so there is never concurrent access.
        """
        return self.db

    def _insert_batch_with_retry(
        self,
        db: api.VectorDB,
        retry_idx: int = 0,
        **insert_kwargs,
    ) -> int:
        """Insert a single batch with retry logic. Returns inserted count."""
        if getattr(self, "workload_kind", WorkloadKind.VECTOR) == WorkloadKind.FULL_TEXT:
            insert_count, error = db.insert_documents(**insert_kwargs)
        else:
            insert_count, error = db.insert_embeddings(**insert_kwargs)
        if error is not None:
            log.warning(f"Insert failed, try_idx={retry_idx}, Exception: {error}")
            if getattr(error, "non_retryable", False):
                msg = f"Non-retryable insert failure after {insert_count} inserted rows: {error}"
                raise RuntimeError(msg) from error
            retry_idx += 1
            if retry_idx <= config.MAX_INSERT_RETRY:
                time.sleep(retry_idx)
                return self._insert_batch_with_retry(
                    db,
                    retry_idx,
                    **insert_kwargs,
                )
            msg = f"Insert failed and retried more than {config.MAX_INSERT_RETRY} times"
            raise RuntimeError(msg)
        return insert_count

    def _worker_insert(self, **insert_kwargs) -> int:
        """Worker function: insert a batch with retry."""
        db = self._get_thread_db()
        return self._insert_batch_with_retry(db, **insert_kwargs)

    def _next_batch(self) -> dict | None:
        if getattr(self, "workload_kind", WorkloadKind.VECTOR) == WorkloadKind.FULL_TEXT:
            return self._next_fts_batch()
        return self._next_vector_batch()

    def _next_vector_batch(self) -> dict | None:
        """Pull the next batch from the shared dataset iterator.

        Thread-safe: only one thread reads from the iterator at a time.
        Returns None when the iterator is exhausted.
        """
        stop_event = getattr(self, "_stop_event", None)
        if stop_event is not None and stop_event.is_set():
            return None
        if self._deadline is not None and time.perf_counter() >= self._deadline:
            return None
        with self._iter_lock:
            stop_event = getattr(self, "_stop_event", None)
            if stop_event is not None and stop_event.is_set():
                return None
            try:
                data_df = next(self._dataset_iter)
            except StopIteration:
                return None

        all_metadata = data_df[self.dataset.data.train_id_field].tolist()
        emb_np = np.stack(data_df[self.dataset.data.train_vector_field])
        if self.normalize:
            all_embeddings = (emb_np / np.linalg.norm(emb_np, axis=1)[:, np.newaxis]).tolist()
        else:
            all_embeddings = emb_np.tolist()
        del emb_np

        labels_data = None
        if self.filters.type == FilterOp.StrEqual or self.with_scalar_labels:
            label_field = self.filters.label_field if self.filters.type == FilterOp.StrEqual else "labels"
            if self.dataset.data.scalar_labels_file_separated:
                labels_data = self.dataset.scalar_labels[label_field][all_metadata].to_list()
            else:
                labels_data = data_df[label_field].tolist()

        tenant_labels_data = None
        if self.tenant_case is not None and getattr(self.tenant_case, "is_multitenant", False):
            tenant_labels_data = self.tenant_case.tenant_labels_for_ids(all_metadata)

        insert_kwargs = {
            "embeddings": all_embeddings,
            "metadata": all_metadata,
            "labels_data": labels_data,
        }
        if tenant_labels_data is not None:
            insert_kwargs["tenant_labels_data"] = tenant_labels_data
        if self.filters.type == FilterOp.NumRange:
            field = self.filters.int_field
            insert_kwargs["int_data"] = {field: self.dataset.scalar_labels[field][all_metadata].to_list()}
        return insert_kwargs

    def _next_fts_batch(self) -> dict | None:
        stop_event = getattr(self, "_stop_event", None)
        if stop_event is not None and stop_event.is_set():
            return None
        if self._deadline is not None and time.perf_counter() >= self._deadline:
            return None
        with self._iter_lock:
            stop_event = getattr(self, "_stop_event", None)
            if stop_event is not None and stop_event.is_set():
                return None
            batch = self._prefetched_fts_batch
            if batch is not None:
                self._prefetched_fts_batch = None
            else:
                try:
                    batch = next(self._dataset_iter)
                except StopIteration:
                    return None

        doc_ids = []
        texts = []
        filter_ids = []
        for doc in batch:
            doc_ids.append(doc.doc_id if hasattr(doc, "doc_id") else str(doc["doc_id"]))
            texts.append(doc.text if hasattr(doc, "text") else doc["text"])
            filter_id = doc.filter_id if hasattr(doc, "filter_id") else doc.get("filter_id", None)
            filter_ids.append(filter_id)
        insert_kwargs = {"texts": texts, "doc_ids": doc_ids}
        if any(filter_id is not None for filter_id in filter_ids):
            insert_kwargs["filter_ids"] = filter_ids
        return insert_kwargs

    def _worker_loop(self) -> int:
        """Worker loop: pull batches from the shared iterator and insert them."""
        total = 0
        try:
            while True:
                batch = self._next_batch()
                if batch is None:
                    break
                total += self._worker_insert(**batch)
        except Exception:
            stop_event = getattr(self, "_stop_event", None)
            if stop_event is not None:
                stop_event.set()
            raise
        return total

    def _uses_tenant_grouped_insert(self) -> bool:
        return (
            getattr(self, "workload_kind", WorkloadKind.VECTOR) == WorkloadKind.VECTOR
            and self.tenant_case is not None
            and getattr(self.tenant_case, "is_multitenant", False)
            and getattr(self.db, "prefers_tenant_grouped_insert", False)
            and self.duration is None
        )

    def _tenant_window_size(self, tenant_count: int) -> int:
        if tenant_count <= 1:
            return max(tenant_count, 1)
        data = getattr(self.dataset, "data", None)
        dataset_size = getattr(data, "size", 0) or 0
        dim = getattr(data, "dim", 0) or 0
        if dataset_size <= 0 or dim <= 0:
            return tenant_count
        rows_per_tenant = max(1, (dataset_size + tenant_count - 1) // tenant_count)
        bytes_per_tenant = rows_per_tenant * dim * 4
        return max(1, min(tenant_count, TENANT_GROUP_WINDOW_TARGET_BYTES // max(bytes_per_tenant, 1)))

    def _collect_tenant_window(self, window_set: set[str], read_batch_size: int) -> dict[str, list[dict]]:
        needs_labels = self.filters.type == FilterOp.StrEqual or self.with_scalar_labels
        label_field = self.filters.label_field if self.filters.type == FilterOp.StrEqual else "labels"
        range_field = self.filters.int_field if self.filters.type == FilterOp.NumRange else None
        grouped: dict[str, list[dict]] = {}

        for data_df in self.dataset.iter_batches(read_batch_size):
            ids = data_df[self.dataset.data.train_id_field].tolist()
            tenants = self.tenant_case.tenant_labels_for_ids(ids)
            idxs_by_tenant: dict[str, list[int]] = {}
            for idx, tenant in enumerate(tenants):
                if tenant in window_set:
                    idxs_by_tenant.setdefault(tenant, []).append(idx)
            if not idxs_by_tenant:
                continue

            raw_embs = data_df[self.dataset.data.train_vector_field]
            all_labels = None
            if needs_labels:
                if self.dataset.data.scalar_labels_file_separated:
                    all_labels = self.dataset.scalar_labels[label_field][ids].to_list()
                else:
                    all_labels = data_df[label_field].tolist()
            all_int_vals = self.dataset.scalar_labels[range_field][ids].to_list() if range_field is not None else None

            for tenant, idxs in idxs_by_tenant.items():
                emb_np = np.asarray(np.stack(raw_embs.iloc[idxs]), dtype=np.float32)
                grouped.setdefault(tenant, []).append(
                    {
                        "metadata": [ids[i] for i in idxs],
                        "embeddings": emb_np,
                        "labels": [all_labels[i] for i in idxs] if all_labels is not None else None,
                        "int_vals": [all_int_vals[i] for i in idxs] if all_int_vals is not None else None,
                    }
                )
        return grouped

    def _insert_single_tenant_chunks(self, tenant: str, chunks: list[dict]) -> int:
        metadata = [row_id for chunk in chunks for row_id in chunk["metadata"]]
        emb_np = chunks[0]["embeddings"] if len(chunks) == 1 else np.concatenate([c["embeddings"] for c in chunks])
        if self.normalize:
            emb_np = emb_np / np.linalg.norm(emb_np, axis=1)[:, np.newaxis]
        labels = [label for chunk in chunks for label in chunk["labels"]] if chunks[0]["labels"] is not None else None
        range_field = self.filters.int_field if self.filters.type == FilterOp.NumRange else None
        int_vals = (
            [val for chunk in chunks for val in chunk["int_vals"]]
            if range_field is not None and chunks[0]["int_vals"] is not None
            else None
        )

        total = 0
        for offset in range(0, len(metadata), self.batch_size):
            end = offset + self.batch_size
            batch_meta = metadata[offset:end]
            insert_kwargs = {
                "embeddings": emb_np[offset:end].tolist(),
                "metadata": batch_meta,
                "labels_data": labels[offset:end] if labels is not None else None,
                "tenant_labels_data": [tenant] * len(batch_meta),
            }
            if range_field is not None and int_vals is not None:
                insert_kwargs["int_data"] = {range_field: int_vals[offset:end]}
            total += self._worker_insert(**insert_kwargs)
        return total

    def _insert_tenant_grouped(self) -> int:
        tenant_labels = self.tenant_case.tenant_labels()
        window_size = self._tenant_window_size(len(tenant_labels))
        read_batch_size = max(self.batch_size, TENANT_GROUP_READ_BATCH_MIN)
        total = 0

        for start_idx in range(0, len(tenant_labels), window_size):
            window_tenants = tenant_labels[start_idx : start_idx + window_size]
            grouped = self._collect_tenant_window(set(window_tenants), read_batch_size)
            if not grouped:
                continue
            log.info(
                "Inserting grouped multitenant window tenants=%s..%s (%s active tenants, max_workers=%s)",
                window_tenants[0],
                window_tenants[-1],
                len(grouped),
                self.max_workers,
            )
            with self._create_executor() as executor:
                for tenant in window_tenants:
                    chunks = grouped.pop(tenant, None)
                    if chunks:
                        executor.submit(self._insert_single_tenant_chunks, tenant, chunks)
                batch_results = executor.wait_all()
            errors = [r.error for r in batch_results if r.error is not None]
            if errors:
                for err in errors:
                    log.warning(f"Batch insert error: {err}")
                raise errors[0]
            total += sum(r.value for r in batch_results)
        return total

    def task(self) -> int:
        """Insert entire dataset using concurrent executor. Runs in subprocess."""
        count = 0
        self._iter_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._deadline = None if self.duration is None else time.perf_counter() + self.duration
        use_tenant_grouped = self._uses_tenant_grouped_insert()
        if not use_tenant_grouped:
            self._dataset_iter = self.dataset.iter_batches(self.batch_size)
            if getattr(self, "workload_kind", WorkloadKind.VECTOR) == WorkloadKind.FULL_TEXT:
                # Prime lazy ir_datasets document preparation before timed backend inserts.
                self._prefetched_fts_batch = next(self._dataset_iter, None)

        with self.db.init():
            log.info(
                f"({mp.current_process().name:16}) Start concurrent insert, "
                f"batch_size={self.batch_size}, max_workers={self.max_workers}, "
                f"workload={self.workload_kind}, tenant_grouped={use_tenant_grouped}"
            )
            start = time.perf_counter()

            if use_tenant_grouped:
                count = self._insert_tenant_grouped()
            else:
                with self._create_executor() as executor:
                    for _ in range(self.max_workers):
                        executor.submit(self._worker_loop)

                    batch_results = executor.wait_all()

                # Log all errors, then raise the first one
                errors = [r.error for r in batch_results if r.error is not None]
                if errors:
                    for err in errors:
                        log.warning(f"Batch insert error: {err}")
                    raise errors[0]

                count = sum(r.value for r in batch_results)

            log.info(
                f"({mp.current_process().name:16}) Finish concurrent insert, "
                f"count={count}, dur={time.perf_counter() - start:.2f}s"
            )
        return count

    @time_it
    def _insert_all_batches(self) -> int:
        """Performance case only: run task() in subprocess with timeout."""
        if getattr(self, "workload_kind", WorkloadKind.VECTOR) == WorkloadKind.FULL_TEXT:
            # FTS datasets come from ir_datasets, whose loaded objects may contain
            # lambdas or handles that cannot be pickled by ProcessPoolExecutor.
            # Keep FTS loading in this process and use threads to overlap the
            # I/O-bound insert RPCs instead of Python CPU-bound work.
            with timeout(self.timeout, lambda: LoadTimeoutError(self.timeout)):
                return self.task()
        with concurrent.futures.ProcessPoolExecutor(
            mp_context=mp.get_context("spawn"),
            max_workers=1,
        ) as executor:
            future = executor.submit(self.task)
            try:
                count = future.result(timeout=self.timeout)
            except TimeoutError as e:
                msg = f"VectorDB load dataset timeout in {self.timeout}"
                log.warning(msg)
                kill_proc_tree(pids=list(executor._processes.keys()))
                raise PerformanceTimeoutError(msg) from e
            except Exception as e:
                log.warning(f"VectorDB load dataset error: {e}")
                raise e from e
            else:
                return count

    def run(self) -> int:
        """Insert full dataset concurrently. Returns total inserted count."""
        count, _ = self._insert_all_batches()
        return count
