"""Schema-preserving 1B-clean excerpts and their fixed exact-neighbor search data."""
import json
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import ClassVar

import numpy as np
import pyarrow.parquet as pq

from .dataset import BaseDataset, DatasetManager, MetricType, SearchDatasetFiles, SizeLabel
from .filter import non_filter
from .prepare_widetable import K, QUERY_COUNT, SIZES, sha


class WideTable(BaseDataset):
    name: str = "Wide-table 1B clean"
    dim: int = 768
    metric_type: MetricType = MetricType.COSINE
    use_shuffled: bool = False
    with_gt: bool = True
    with_remote_resource: bool = False
    _size_label: ClassVar = {n: SizeLabel(n, str(n), n // 500_000) for n in SIZES}


class WideTableManager(DatasetManager):
    def resolve_search_files(self, *, k, filters=non_filter):
        if not 1 <= k <= K or filters != non_filter:
            raise ValueError("Wide-table search supports unfiltered top-1 through top-100")
        return SearchDatasetFiles("queries.npy", f"neighbors-{self.data.size}.npy", K, QUERY_COUNT)

    def max_search_k(self, filters=non_filter):
        return K

    def prepare(self, source=None, filters=non_filter, with_train_files=True, with_scalar_labels=False, k=K):
        files = self.resolve_search_files(k=k, filters=filters)
        root = Path(os.environ["VDBBENCH_WIDETABLE_DIR"])
        manifest = root / "search-manifest.json"
        revision = sha(manifest)
        expected = os.environ.get("VDBBENCH_WIDETABLE_REVISION")
        if expected and revision != expected:
            raise ValueError("Wide-table manifest differs from the pinned revision")
        meta = json.loads(manifest.read_text())
        if meta["field"] != "emb_768" or meta["metric"] != "COSINE" or meta["k"] != K:
            raise ValueError("Wide-table manifest has incompatible search settings")
        def read(name, checksum):
            path = root / name
            if sha(path) != checksum:
                raise ValueError(f"Wide-table checksum mismatch: {name}")
            return np.load(path, allow_pickle=False)
        queries = read(files.test_file, meta["queries_sha256"])
        ids = read(files.gt_file, meta["sizes"][str(self.data.size)])
        if (queries.shape != (QUERY_COUNT, 768) or not np.isfinite(queries).all()
                or ids.shape != (QUERY_COUNT, K) or ids.dtype.kind not in "iu"
                or ids.min() < 0 or ids.max() >= self.data.size
                or any(len(set(row)) != K for row in ids)):
            raise ValueError("Invalid wide-table queries or ground truth")
        self.test_data = queries.tolist()
        self.gt_data = ids.tolist()
        self.train_files = []
        total = 0
        for part in meta["parts"]:
            path = root / part["path"]
            if Path(part["path"]).name != part["path"] or sha(path) != part["sha256"]:
                raise ValueError(f"Wrong corpus shard: {path.name}")
            if pq.ParquetFile(path).metadata.num_rows != part["rows"]:
                raise ValueError(f"Wrong shard row count: {path.name}")
            self.train_files.append(str(path))
            total += part["rows"]
            if total >= self.data.size:
                break
        if total != self.data.size:
            raise ValueError("Incomplete wide-table prefix")
        self.result_metadata = {"revision": revision, "ground_truth_file": files.gt_file,
                                "query_sha256": meta["queries_sha256"],
                                "ground_truth_sha256": meta["sizes"][str(self.data.size)]}
        return True

    def iter_batches(self, batch_size):
        offset = 0
        for path in self.train_files:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
                rows = batch.to_pylist()
                for row in rows:
                    dynamic = json.loads(row.pop("$meta"))
                    if not isinstance(dynamic, dict) or row.keys() & dynamic.keys() or "calibration_id" in dynamic:
                        raise ValueError("Invalid wide-table dynamic fields")
                    row.update(dynamic, calibration_id=offset)
                    offset += 1
                yield rows

    def insert(self, db, workers, batch_size):
        def send(rows):
            response = db.client.insert(db.collection_name, rows, timeout=60)
            if response["insert_count"] != len(rows):
                raise RuntimeError("Incomplete wide-table insert")
            return len(rows)
        count = 0
        with db.init(), ThreadPoolExecutor(max_workers=workers) as pool:
            pending = deque()
            for rows in self.iter_batches(batch_size):
                pending.append(pool.submit(send, rows))
                if len(pending) >= workers:
                    count += pending.popleft().result()
            count += sum(f.result() for f in pending)
        if count != self.data.size:
            raise RuntimeError("Wide-table insert count differs from the configured prefix")
        return count
