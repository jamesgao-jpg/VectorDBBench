from unittest.mock import MagicMock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from vectordb_bench.backend.cases import CaseType
from vectordb_bench.backend.prepare_widetable import merge_neighbors


def test_prefix_cases():
    cases = [CaseType.WideTable500K, CaseType.WideTable2M, CaseType.WideTable6M, CaseType.WideTable10M]
    for case, rows in zip(cases, (500000, 2000000, 6000000, 10000000), strict=True):
        dataset = case.case_cls().dataset
        assert dataset.data.size == rows
        assert dataset.resolve_search_files(k=100).gt_file == f"neighbors-{rows}.npy"
        with pytest.raises(ValueError):
            dataset.resolve_search_files(k=101)


def test_exact_prefix_ties_and_short_last_block():
    scores = np.array([[0.4, 0.8, 0.8, 0.8, 0.8, 0.9, -0.1], [1., 1., 1., 1., 1., 1., 1.]])
    best = np.full((2, 3), -np.inf)
    ids = np.full((2, 3), -1)
    for offset in (0, 4):
        block = scores[:, offset:offset + 4]
        merge_neighbors(block, offset, best, ids, min(3, block.shape[1]))
    np.testing.assert_array_equal(ids, [[5, 1, 2], [0, 1, 2]])
    merge_neighbors(np.array([[1.], [0.]]), 7, best, ids, 1)
    np.testing.assert_array_equal(ids, [[7, 5, 1], [0, 1, 2]])


def test_full_rows_stable_ids_across_shards(tmp_path):
    data = CaseType.WideTable500K.case_cls().dataset
    for i in range(2):
        path = tmp_path / f"shard-{i}.parquet"
        pq.write_table(pa.Table.from_pylist([{"emb_768": [1.], "emb_128": [2.], "struct_tokens": [{"token_tag": "a"}],
                                              "$meta": '{"test":4}'}]), path)
        data.train_files.append(str(path))
    rows = [b[0] for b in data.iter_batches(1)]
    assert [row["calibration_id"] for row in rows] == [0, 1]
    assert rows[1]["test"] == 4 and rows[1]["struct_tokens"] == [{"token_tag": "a"}]
    db = MagicMock()
    db.client.insert.return_value = {"insert_count": 0}
    with pytest.raises(RuntimeError, match="Incomplete wide-table insert"):
        data.insert(db, 1, 1)
