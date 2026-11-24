"""Prepare fixed COSINE queries and exact neighbors for the staged 1B-clean prefixes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SIZES = (500_000, 2_000_000, 6_000_000, 10_000_000)
K = 100
QUERY_COUNT = 1000


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def vectors(column):
    array = np.stack(column.to_numpy(zero_copy_only=False)).astype(np.float32)
    if array.shape[1:] != (768,) or not np.isfinite(array).all():
        raise ValueError("Invalid emb_768 vectors")
    return array


def normalized(array):
    array = array.astype(np.float64)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero vector in COSINE workload")
    return array / norms


def merge_neighbors(scores, offset, best_scores, best_ids, k):
    # Resolve ties at the cutoff by ascending inserted primary key.
    cutoffs = np.partition(scores, scores.shape[1] - k, axis=1)[:, -k]
    for i, cutoff in enumerate(cutoffs):
        above = np.flatnonzero(scores[i] > cutoff)
        equal = np.flatnonzero(scores[i] == cutoff)[:k - len(above)]
        keep = np.concatenate((above, equal))
        values = np.concatenate((best_scores[i], scores[i, keep]))
        ids = np.concatenate((best_ids[i], offset + keep))
        order = np.lexsort((ids, -values))[:best_ids.shape[1]]
        best_scores[i], best_ids[i] = values[order], ids[order]


def prepare(corpus, anchor, output):
    parts = json.loads((corpus / "sample-10m.json").read_text())["parts"]
    anchor_meta = json.loads((anchor / "sample-manifest.json").read_text())
    source = anchor / "source" / "wide_table_0000.parquet"
    heldout_group = 1
    if (source.name in {p["path"] for p in parts}
            or heldout_group in {g["row_group"] for g in anchor_meta["row_groups_per_shard"]}):
        raise ValueError("Query source overlaps the corpus")
    output.mkdir(parents=True, exist_ok=True)
    query_column = pq.ParquetFile(source).read_row_group(heldout_group, columns=["emb_768"]).column(0)
    # Spread the fixed queries across the entire held-out row group.
    indices = np.linspace(0, len(query_column) - 1, QUERY_COUNT, dtype=int)
    queries = vectors(query_column.take(indices))
    np.save(output / "queries.npy", queries)
    query_unit = normalized(queries)
    best_scores = np.full((len(queries), K), -np.inf)
    best_ids = np.full((len(queries), K), -1, dtype=np.int64)
    metadata = {"field": "emb_768", "metric": "COSINE", "k": K, "query_count": len(queries),
                "query_source": source.name, "query_row_group": heldout_group, "query_source_sha256": sha(source),
                "queries_sha256": sha(output / "queries.npy"), "sizes": {}, "parts": []}
    offset = 0
    for part in parts:
        path = corpus / part["path"]
        checksum = sha(path)
        if part.get("sha256", checksum) != checksum:
            raise ValueError(f"Checksum mismatch in {path.name}")
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows != part["rows"]:
            raise ValueError(f"Unexpected row count in {path.name}")
        for batch in parquet.iter_batches(batch_size=8192, columns=["emb_768"]):
            scores = query_unit @ normalized(vectors(batch.column(0))).T
            merge_neighbors(scores, offset, best_scores, best_ids, min(K, batch.num_rows))
            offset += batch.num_rows
        metadata["parts"].append({"path": path.name, "rows": part["rows"], "sha256": checksum})
        if offset in SIZES:
            truth = output / f"neighbors-{offset}.npy"
            np.save(truth, best_ids)
            metadata["sizes"][str(offset)] = sha(truth)
        print(f"Scored {offset:,} rows", flush=True)
    if set(map(int, metadata["sizes"])) != set(SIZES):
        raise ValueError("Incomplete corpus prefixes")
    tmp = output / "search-manifest.tmp"
    tmp.write_text(json.dumps(metadata, indent=2) + "\n")
    tmp.replace(output / "search-manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "anchor", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.corpus, args.anchor, args.output)
