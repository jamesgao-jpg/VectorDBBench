from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from pytest import MonkeyPatch

from vectordb_bench.backend.clients.api import MetricType
from vectordb_bench.backend.clients.turbopuffer import cli as turbopuffer_cli
from vectordb_bench.backend.clients.turbopuffer import turbopuffer as turbopuffer_client
from vectordb_bench.backend.clients.turbopuffer.turbopuffer import TurboPuffer


def test_turbopuffer_cli_accepts_multitenant_namespace_prefix_and_metric_type(
    monkeypatch: MonkeyPatch,
) -> None:
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(turbopuffer_cli, "run", fake_run)

    result = CliRunner().invoke(
        turbopuffer_cli.TurboPuffer,
        [
            "--skip-drop-old",
            "--skip-load",
            "--skip-search-serial",
            "--search-concurrent",
            "--case-type",
            "CloudMultiTenantSearchCase",
            "--api-key",
            "secret",
            "--region",
            "aws-us-west-2",
            "--namespace",
            "cohere10m_multitenant",
            "--multitenant-namespace-prefix",
            "cohere10m_",
            "--scalar-payload-label-field",
            "scalar_label",
            "--metric-type",
            "COSINE",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0
    assert captured["db_config"].multitenant_namespace_prefix == "cohere10m_"
    assert captured["db_config"].scalar_payload_label_field == "scalar_label"
    assert captured["db_case_config"].metric_type == MetricType.COSINE
    assert captured["db_case_config"].multitenant_warmup_policy == "none"


def test_turbopuffer_cli_skips_pin_namespace_during_dry_run(monkeypatch: MonkeyPatch) -> None:
    calls = []
    captured = {}

    def fake_metadata_request(api_key, region, namespace, method, payload=None, api_base_url=None):
        calls.append((method, payload, api_key, region, namespace, api_base_url))
        return {}

    def fake_wait_for_pinning(api_key, region, namespace, replicas, api_base_url=None, timeout=None):
        calls.append(("WAIT", replicas, api_key, region, namespace, api_base_url, timeout))
        return {"pinning": {"replicas": replicas, "status": {"ready_replicas": replicas}}}

    def fake_run(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(turbopuffer_client, "namespace_metadata_request", fake_metadata_request)
    monkeypatch.setattr(turbopuffer_client, "wait_for_namespace_pinning", fake_wait_for_pinning)
    monkeypatch.setattr(turbopuffer_cli, "run", fake_run)

    result = CliRunner().invoke(
        turbopuffer_cli.TurboPuffer,
        [
            "--skip-drop-old",
            "--skip-load",
            "--skip-search-serial",
            "--search-concurrent",
            "--case-type",
            "CloudPayloadSearchCase",
            "--api-key",
            "secret",
            "--region",
            "aws-us-west-2",
            "--namespace",
            "laion100m",
            "--pin-namespace",
            "--pin-replicas",
            "2",
            "--pin-timeout",
            "7200",
            "--metric-type",
            "COSINE",
            "--disable-backpressure",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert calls == []
    assert captured["db_config"].pin_namespace is False
    assert captured["db_config"].pin_namespace_requested is True
    assert captured["db_config"].pin_replicas == 2
    assert captured["db_config"].pin_timeout == 7200
    assert captured["db_config"].pin_target_namespace_count == 1
    assert captured["db_case_config"].metric_type == MetricType.COSINE
    assert captured["db_case_config"].disable_backpressure is True


def test_turbopuffer_cli_accepts_multitenant_warmup_policy(
    monkeypatch: MonkeyPatch,
) -> None:
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(turbopuffer_cli, "run", fake_run)

    result = CliRunner().invoke(
        turbopuffer_cli.TurboPuffer,
        [
            "--case-type",
            "CloudMultiTenantSearchCase",
            "--api-key",
            "secret",
            "--region",
            "aws-us-west-2",
            "--multitenant-warmup-policy",
            "all",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured["db_case_config"].multitenant_warmup_policy == "all"


def test_turbopuffer_multitenant_optimize_skips_base_namespace_by_default(
    monkeypatch: MonkeyPatch,
) -> None:
    warmed = []
    hinted = []

    class FakeNamespace:
        def __init__(self, name: str):
            self.name = name

        def hint_cache_warm(self):
            warmed.append(self.name)
            return SimpleNamespace(status="ACCEPTED", message="cache warm hint accepted")

        def metadata(self):
            return SimpleNamespace(index=SimpleNamespace(status="up-to-date", unindexed_bytes=0))

    class FakeClient:
        def namespace(self, name: str):
            return FakeNamespace(name)

    def fake_hint_read_only(api_key, region, namespace, api_base_url=None):
        hinted.append(namespace)
        return {"status": "accepted"}

    monkeypatch.setattr(turbopuffer_client.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(turbopuffer_client, "namespace_hint_read_only_request", fake_hint_read_only)
    db = object.__new__(TurboPuffer)
    db.client = FakeClient()
    db.ns = FakeNamespace("base")
    db.namespace = "base"
    db.api_key = "secret"
    db.region = "aws-us-west-2"
    db.api_base_url = None
    db.multitenant_namespace_prefix = "mt_"
    db.multitenant_tenant_labels = ["tenant_0000", "tenant_0001"]
    db._ns_cache = {}
    db.db_case_config = SimpleNamespace(time_wait_warmup=1, multitenant_warmup_policy="none")

    db.optimize()

    assert warmed == []
    assert sorted(hinted) == ["mt_tenant_0000", "mt_tenant_0001"]


def test_turbopuffer_multitenant_optimize_can_warm_all_tenant_namespaces(
    monkeypatch: MonkeyPatch,
) -> None:
    warmed = []
    hinted = []

    class FakeNamespace:
        def __init__(self, name: str):
            self.name = name

        def hint_cache_warm(self):
            warmed.append(self.name)
            return SimpleNamespace(status="ACCEPTED", message="cache warm hint accepted")

        def metadata(self):
            return SimpleNamespace(index=SimpleNamespace(status="up-to-date", unindexed_bytes=0))

    class FakeClient:
        def namespace(self, name: str):
            return FakeNamespace(name)

    def fake_hint_read_only(api_key, region, namespace, api_base_url=None):
        hinted.append(namespace)
        return {"status": "accepted"}

    monkeypatch.setattr(turbopuffer_client.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(turbopuffer_client, "namespace_hint_read_only_request", fake_hint_read_only)
    db = object.__new__(TurboPuffer)
    db.client = FakeClient()
    db.ns = FakeNamespace("base")
    db.namespace = "base"
    db.api_key = "secret"
    db.region = "aws-us-west-2"
    db.api_base_url = None
    db.multitenant_namespace_prefix = "mt_"
    db.multitenant_tenant_labels = ["tenant_0000", "tenant_0001"]
    db._ns_cache = {}
    db.db_case_config = SimpleNamespace(time_wait_warmup=1, multitenant_warmup_policy="all")

    db.optimize()

    assert warmed == ["mt_tenant_0000", "mt_tenant_0000", "mt_tenant_0001", "mt_tenant_0001"]
    assert sorted(hinted) == ["mt_tenant_0000", "mt_tenant_0001"]


def test_turbopuffer_cli_skips_multitenant_pin_namespaces_during_dry_run(
    monkeypatch: MonkeyPatch,
) -> None:
    calls = []
    captured = {}

    def fake_metadata_request(api_key, region, namespace, method, payload=None, api_base_url=None):
        calls.append((method, namespace, payload))
        return {}

    def fake_wait_for_pinning(api_key, region, namespace, replicas, api_base_url=None, timeout=None):
        calls.append(("WAIT", namespace, replicas))
        return {"pinning": {"replicas": replicas, "status": {"ready_replicas": replicas}}}

    def fake_run(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(turbopuffer_client, "namespace_metadata_request", fake_metadata_request)
    monkeypatch.setattr(turbopuffer_client, "wait_for_namespace_pinning", fake_wait_for_pinning)
    monkeypatch.setattr(turbopuffer_cli, "run", fake_run)

    result = CliRunner().invoke(
        turbopuffer_cli.TurboPuffer,
        [
            "--skip-drop-old",
            "--skip-load",
            "--skip-search-serial",
            "--search-concurrent",
            "--case-type",
            "CloudMultiTenantSearchCase",
            "--tenant-count",
            "2",
            "--tenant-prefix",
            "tenant_",
            "--tenant-id-width",
            "4",
            "--api-key",
            "secret",
            "--region",
            "aws-us-west-2",
            "--namespace",
            "unused_single_namespace",
            "--multitenant-namespace-prefix",
            "cohere10m_",
            "--pin-namespace",
            "--pin-replicas",
            "1",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert calls == []
    assert captured["db_config"].pin_namespace is False
    assert captured["db_config"].pin_namespace_requested is True
    assert captured["db_config"].pin_target_namespace_count == 2
    assert captured["db_config"].multitenant_namespace_prefix == "cohere10m_"


def test_turbopuffer_unpin_namespace_uses_pin_timeout(monkeypatch: MonkeyPatch) -> None:
    calls = []

    def fake_metadata_request(api_key, region, namespace, method, payload=None, api_base_url=None):
        calls.append((method, payload, api_key, region, namespace, api_base_url))
        return {}

    def fake_wait_for_pinning(api_key, region, namespace, replicas, api_base_url=None, timeout=None):
        calls.append(("WAIT", replicas, api_key, region, namespace, api_base_url, timeout))
        return {"pinning": None}

    monkeypatch.setattr(turbopuffer_client, "namespace_metadata_request", fake_metadata_request)
    monkeypatch.setattr(turbopuffer_client, "wait_for_namespace_pinning", fake_wait_for_pinning)

    result = CliRunner().invoke(
        turbopuffer_cli.TurboPufferUnpin,
        [
            "--api-key",
            "secret",
            "--region",
            "aws-us-west-2",
            "--namespace",
            "laion100m",
            "--pin-timeout",
            "7200",
        ],
    )

    assert result.exit_code == 0, result.output
    assert calls == [
        ("PATCH", {"pinning": None}, "secret", "aws-us-west-2", "laion100m", None),
        ("WAIT", None, "secret", "aws-us-west-2", "laion100m", None, 7200),
    ]


def test_turbopuffer_fts_insert_declares_filter_id_filterable() -> None:
    writes = []

    class FakeNamespace:
        def write(self, **kwargs):
            writes.append(kwargs)

    db = object.__new__(TurboPuffer)
    db.ns = FakeNamespace()
    db._is_fts = True
    db._text_field = "text"
    db._scalar_id_field = "id"
    db._filter_id_field = "filter_id"
    db.db_case_config = SimpleNamespace(disable_backpressure=False)

    count, error = db.insert_documents(
        texts=["alpha", "beta"],
        doc_ids=["doc-1", "doc-2"],
        filter_ids=[10, 20],
    )

    assert error is None
    assert count == 2
    assert writes == [
        {
            "upsert_columns": {
                "id": ["doc-1", "doc-2"],
                "text": ["alpha", "beta"],
                "filter_id": [10, 20],
            },
            "schema": {
                "text": {
                    "type": "string",
                    "full_text_search": True,
                },
                "filter_id": {
                    "type": "int",
                    "filterable": True,
                },
            },
            "disable_backpressure": False,
        }
    ]


def test_turbopuffer_warm_cache_polls_until_not_already_warming(
    monkeypatch: MonkeyPatch,
) -> None:
    responses = iter(
        [
            SimpleNamespace(status="ACCEPTED", message="cache warm hint accepted"),
            SimpleNamespace(status="ACCEPTED", message="cache is already warming"),
            SimpleNamespace(status="ACCEPTED", message="cache is already warming"),
            SimpleNamespace(status="ACCEPTED", message="cache warm hint accepted"),
        ]
    )
    calls = 0
    sleeps = []

    class FakeNamespace:
        def hint_cache_warm(self):
            nonlocal calls
            calls += 1
            return next(responses)

    monkeypatch.setattr(turbopuffer_client.time, "sleep", sleeps.append)

    TurboPuffer._warm_cache(FakeNamespace())

    assert calls == 4
    assert sleeps == [5, 5, 5]


def test_turbopuffer_wait_for_index_times_out(monkeypatch: MonkeyPatch) -> None:
    assert turbopuffer_client.INDEX_TIMEOUT == 24 * 60 * 60
    now = [0.0]

    def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    class FakeNamespace:
        def metadata(self):
            return SimpleNamespace(index=SimpleNamespace(status="updating", unindexed_bytes=1234))

    monkeypatch.setattr(turbopuffer_client.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(turbopuffer_client.time, "sleep", fake_sleep)

    with pytest.raises(TimeoutError, match="index"):
        TurboPuffer._wait_for_index(FakeNamespace(), timeout=20)

    assert now[0] == 20


def test_turbopuffer_warm_cache_times_out(monkeypatch: MonkeyPatch) -> None:
    assert turbopuffer_client.WARM_CACHE_TIMEOUT == 45 * 60
    now = [0.0]

    def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    class FakeNamespace:
        def hint_cache_warm(self):
            return SimpleNamespace(status="ACCEPTED", message="cache is already warming")

    monkeypatch.setattr(turbopuffer_client.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(turbopuffer_client.time, "sleep", fake_sleep)

    with pytest.raises(TimeoutError, match="cache warming"):
        TurboPuffer._warm_cache(FakeNamespace(), timeout=15)

    assert now[0] == 15


def test_turbopuffer_init_does_not_warm_cache_or_query_metadata(monkeypatch: MonkeyPatch) -> None:
    calls = []

    class FakeNamespace:
        def metadata(self):
            calls.append("metadata")
            return SimpleNamespace(approx_row_count=100)

        def hint_cache_warm(self):
            calls.append("hint_cache_warm")
            return SimpleNamespace(status="ACCEPTED", message="cache warm hint accepted")

    class FakeClient:
        def namespace(self, name: str):
            return FakeNamespace()

    monkeypatch.setattr(TurboPuffer, "_create_client", lambda self: FakeClient())
    db = TurboPuffer(
        dim=2,
        db_config={"api_key": "secret", "region": "aws-us-west-2", "namespace": "laion100m"},
        db_case_config=turbopuffer_client.TurboPufferIndexConfig(metric_type=MetricType.L2),
        drop_old=False,
    )

    with db.init():
        pass

    assert calls == []


def test_turbopuffer_prepare_search_warms_non_empty_single_tenant_namespace(
    monkeypatch: MonkeyPatch,
) -> None:
    warmed = []

    class FakeNamespace:
        def __init__(self, name: str, rows: int):
            self.name = name
            self.rows = rows

        def metadata(self):
            return SimpleNamespace(approx_row_count=self.rows)

        def hint_cache_warm(self):
            warmed.append(self.name)
            return SimpleNamespace(status="ACCEPTED", message="cache warm hint accepted")

    monkeypatch.setattr(turbopuffer_client.time, "sleep", lambda _seconds: None)
    db = object.__new__(TurboPuffer)
    db.namespace = "laion100m"
    db.multitenant_namespace_prefix = "mt_"
    db.multitenant_tenant_labels = []
    db._ns_cache = {}
    db.db_case_config = turbopuffer_client.TurboPufferIndexConfig(metric_type=MetricType.L2)
    db.client = SimpleNamespace(namespace=lambda name: FakeNamespace(name, rows=100))

    db.prepare_search()
    assert warmed == ["laion100m", "laion100m"]

    warmed.clear()
    db._ns_cache = {}
    db.client = SimpleNamespace(namespace=lambda name: FakeNamespace(name, rows=0))
    db.prepare_search()
    assert warmed == []


def test_turbopuffer_prepare_search_respects_multitenant_warmup_policy(
    monkeypatch: MonkeyPatch,
) -> None:
    warmed = []

    class FakeNamespace:
        def __init__(self, name: str):
            self.name = name

        def metadata(self):
            return SimpleNamespace(approx_row_count=50)

        def hint_cache_warm(self):
            warmed.append(self.name)
            return SimpleNamespace(status="ACCEPTED", message="cache warm hint accepted")

    monkeypatch.setattr(turbopuffer_client.time, "sleep", lambda _seconds: None)
    db = object.__new__(TurboPuffer)
    db.namespace = "base"
    db.multitenant_namespace_prefix = "mt_"
    db.multitenant_tenant_labels = ["tenant_0000", "tenant_0001"]
    db._ns_cache = {}
    db.client = SimpleNamespace(namespace=lambda name: FakeNamespace(name))

    db.db_case_config = turbopuffer_client.TurboPufferIndexConfig(
        metric_type=MetricType.COSINE,
        multitenant_warmup_policy=turbopuffer_client.TurboPufferMultitenantWarmupPolicy.NONE,
    )
    db.prepare_search()
    assert warmed == []

    db.db_case_config = turbopuffer_client.TurboPufferIndexConfig(
        metric_type=MetricType.COSINE,
        multitenant_warmup_policy=turbopuffer_client.TurboPufferMultitenantWarmupPolicy.ALL,
    )
    db.prepare_search()
    assert warmed == ["mt_tenant_0000", "mt_tenant_0000", "mt_tenant_0001", "mt_tenant_0001"]


def test_turbopuffer_search_embedding_forwards_best_practice_options() -> None:
    from vectordb_bench.backend.payload import PayloadProfile

    captured = []

    class FakeNamespace:
        def __init__(self):
            self.with_raw_response = SimpleNamespace(query=self._raw_query)

        def _raw_query(self, **kwargs):
            captured.append(kwargs)
            return SimpleNamespace(http_response=SimpleNamespace(content=b'{"rows": [{"id": 42}]}'))

    db = object.__new__(TurboPuffer)
    db.namespace = "laion100m"
    db.consistency_level = "eventual"
    db.expr = ("label", "Eq", "label_1p")
    db._vector_field = "vector"
    db._scalar_payload_label_field = "label"
    db.multitenant_namespace_prefix = "mt_"
    db._ns_cache = {"laion100m": FakeNamespace()}
    db.db_case_config = turbopuffer_client.TurboPufferIndexConfig(
        metric_type=MetricType.L2,
        probes=400,
        vector_type="f16",
    )

    assert db.search_embedding([0.5, 0.25], k=100, payload_profile=PayloadProfile.VECTOR) == [42]
    assert captured[0]["consistency"] == {"level": "eventual"}
    assert captured[0]["include_attributes"] == ["vector"]
    assert captured[0]["vector_encoding"] == "base64"
    assert captured[0]["extra_body"] == {"__debug_settings": {"probes_min": 400, "probes_max": 400}}
    assert isinstance(captured[0]["rank_by"][2], str)

    db.consistency_level = "strong"
    db.db_case_config = turbopuffer_client.TurboPufferIndexConfig(metric_type=MetricType.L2, probes=None)
    assert db.search_embedding([0.5, 0.25], k=10, payload_profile=PayloadProfile.SCALAR_LABEL) == [42]
    assert "consistency" not in captured[1]
    assert "extra_body" not in captured[1]
    assert "vector_encoding" not in captured[1]
    assert captured[1]["include_attributes"] == ["label"]


def test_case_runner_calls_prepare_search_once_only_when_load_skipped(monkeypatch: MonkeyPatch) -> None:
    from contextlib import contextmanager

    from vectordb_bench.backend.cases import CloudPayloadSearchCase
    from vectordb_bench.backend.clients import DB
    from vectordb_bench.backend.clients.api import EmptyDBCaseConfig, VectorDB
    from vectordb_bench.backend.data_source import DatasetSource
    from vectordb_bench.backend.task_runner import CaseRunner, RunningStatus
    from vectordb_bench.models import CaseConfig, CaseType, TaskConfig, TaskStage

    events = []

    class WarmableDB(VectorDB):
        def __init__(self):
            pass

        @contextmanager
        def init(self):
            events.append("init")
            yield

        def prepare_search(self):
            events.append("prepare_search")

        def insert_embeddings(self, embeddings, metadata, labels_data=None, **kwargs):
            return len(embeddings), None

        def search_embedding(self, query, k=100, timeout=None):
            return []

        def optimize(self, data_size=None):
            events.append("optimize")

    class PlainDB(VectorDB):
        def __init__(self):
            pass

        @contextmanager
        def init(self):
            events.append("plain_init")
            yield

        def insert_embeddings(self, embeddings, metadata, labels_data=None, **kwargs):
            return len(embeddings), None

        def search_embedding(self, query, k=100, timeout=None):
            return []

        def optimize(self, data_size=None):
            pass

    def make_runner(db_obj, stages):
        case = CloudPayloadSearchCase()
        task = TaskConfig(
            db=DB.Test,
            db_config=DB.Test.config_cls(),
            db_case_config=EmptyDBCaseConfig(),
            case_config=CaseConfig(case_id=CaseType.CloudPayloadSearchCase),
            stages=stages,
        )
        runner = CaseRunner(
            run_id="run-id",
            config=task,
            ca=case,
            status=RunningStatus.PENDING,
            dataset_source=DatasetSource.S3,
        )
        runner.db = db_obj
        monkeypatch.setattr(runner, "_init_search_runners", lambda: events.append("init_runners"))
        monkeypatch.setattr(runner, "_conc_search", lambda: (100.0, [1], [100.0], [0.1], [0.1], [0.1], [0.1]))
        monkeypatch.setattr(runner, "_load_data", lambda: (10, 1.0))
        monkeypatch.setattr(runner, "_optimize", lambda: (events.append("optimize") or 0.5))
        return runner

    # Skip-load run calls prepare_search once before search runners.
    runner = make_runner(WarmableDB(), [TaskStage.SEARCH_CONCURRENT])
    runner._run_perf_case(drop_old=False)
    assert events == ["init", "prepare_search", "init_runners"]

    # Load + search run skips prepare_search because optimize() already ran.
    events.clear()
    runner = make_runner(WarmableDB(), [TaskStage.DROP_OLD, TaskStage.LOAD, TaskStage.SEARCH_CONCURRENT])
    runner._run_perf_case(drop_old=True)
    assert events == ["optimize", "init_runners"]

    # Backends that do not override prepare_search do not trigger an extra init().
    events.clear()
    runner = make_runner(PlainDB(), [TaskStage.SEARCH_CONCURRENT])
    runner._run_perf_case(drop_old=False)
    assert events == ["init_runners"]


def test_turbopuffer_wait_for_index_waits_while_ann_building(monkeypatch: MonkeyPatch) -> None:
    states = iter(
        [
            SimpleNamespace(index=SimpleNamespace(status="up-to-date", ann={"vector": {"status": "building"}})),
            SimpleNamespace(index=SimpleNamespace(status="up-to-date", ann={"vector": {"status": "ready"}})),
        ]
    )
    sleeps = []

    class FakeNamespace:
        def metadata(self):
            return next(states)

    monkeypatch.setattr(turbopuffer_client.time, "sleep", lambda s: sleeps.append(s))

    TurboPuffer._wait_for_index(FakeNamespace(), timeout=60)
    assert len(sleeps) == 1


def test_turbopuffer_index_config_vector_bytes_per_dim() -> None:
    from vectordb_bench.backend.clients.turbopuffer.config import TurboPufferIndexConfig

    assert TurboPufferIndexConfig(vector_type="f32").vector_bytes_per_dim == 4
    assert TurboPufferIndexConfig(vector_type="f16").vector_bytes_per_dim == 2


def test_turbopuffer_collects_and_merges_per_query_cache_telemetry() -> None:
    responses = iter(
        [
            b'{"rows": [{"id": 1}], "performance": {"cache_temperature": "warm", "cache_hit_ratio": 0.5}}',
            b'{"rows": [{"id": 2}], "performance": {"cache_temperature": "hot", "cache_hit_ratio": 1.0}}',
            b'{"rows": [{"id": 3}], "performance": {"cache_temperature": "hot", "cache_hit_ratio": 1.0}}',
        ]
    )

    class FakeNamespace:
        def __init__(self):
            self.with_raw_response = SimpleNamespace(query=self._raw_query)

        def _raw_query(self, **_kwargs):
            return SimpleNamespace(http_response=SimpleNamespace(content=next(responses)))

    db = object.__new__(TurboPuffer)
    db.namespace = "laion100m"
    db.consistency_level = "eventual"
    db.expr = None
    db._vector_field = "vector"
    db._scalar_payload_label_field = "label"
    db.multitenant_namespace_prefix = "mt_"
    db._ns_cache = {"laion100m": FakeNamespace()}
    db.db_case_config = turbopuffer_client.TurboPufferIndexConfig(metric_type=MetricType.L2)
    db.reset_search_telemetry()

    assert db.search_embedding([0.1, 0.2], k=10) == [1]
    assert db.search_embedding([0.1, 0.2], k=10) == [2]
    worker_a = db.collect_search_telemetry()
    assert worker_a is not None

    db.reset_search_telemetry()
    assert db.search_embedding([0.1, 0.2], k=10) == [3]
    worker_b = db.collect_search_telemetry()
    assert worker_b is not None

    merged_mixed = TurboPuffer.merge_search_telemetry([worker_a, worker_b])
    assert merged_mixed == {
        "cache_temperature": "mixed",
        "cache_hit_ratio": round(2.5 / 3, 6),
        "cache_hit_ratio_min": 0.5,
        "cache_hit_ratio_max": 1.0,
        "cache_temperature_counts": {"warm": 1, "hot": 2},
        "query_count": 3,
        "source": "measured_per_query",
    }
    merged_hot = TurboPuffer.merge_search_telemetry([worker_b])
    assert merged_hot["cache_temperature"] == "hot"
    assert merged_hot["cache_hit_ratio"] == 1.0
    assert merged_hot["cache_hit_ratio_min"] == 1.0


def test_case_runner_records_turbopuffer_cache_telemetry_in_additional_parameters(monkeypatch: MonkeyPatch) -> None:
    from contextlib import contextmanager

    from vectordb_bench.backend.cases import CloudPayloadSearchCase
    from vectordb_bench.backend.clients import DB
    from vectordb_bench.backend.clients.api import EmptyDBCaseConfig, VectorDB
    from vectordb_bench.backend.data_source import DatasetSource
    from vectordb_bench.backend.task_runner import CaseRunner, RunningStatus
    from vectordb_bench.models import CaseConfig, CaseType, TaskConfig, TaskStage

    class TelemetryDB(VectorDB):
        search_telemetry_key = "turbopuffer_cache"

        def __init__(self):
            pass

        @contextmanager
        def init(self):
            yield

        def insert_embeddings(self, embeddings, metadata, labels_data=None, **kwargs):
            return len(embeddings), None

        def search_embedding(self, query, k=100, timeout=None):
            return []

        def optimize(self, data_size=None):
            pass

    task = TaskConfig(
        db=DB.Test,
        db_config=DB.Test.config_cls(),
        db_case_config=EmptyDBCaseConfig(),
        case_config=CaseConfig(case_id=CaseType.CloudPayloadSearchCase),
        stages=[TaskStage.SEARCH_CONCURRENT, TaskStage.SEARCH_SERIAL],
    )
    runner = CaseRunner(
        run_id="run-tel",
        config=task,
        ca=CloudPayloadSearchCase(),
        status=RunningStatus.PENDING,
        dataset_source=DatasetSource.S3,
    )
    runner.db = TelemetryDB()
    runner.search_runner = SimpleNamespace(
        last_search_telemetry=[
            {
                "cache_temperature": "warm",
                "cache_hit_ratio": 0.9,
                "cache_hit_ratio_min": 0.5,
                "cache_hit_ratio_max": 1.0,
                "cache_temperature_counts": {"warm": 10},
                "query_count": 10,
                "source": "measured_per_query",
            },
            {
                "cache_temperature": "hot",
                "cache_hit_ratio": 1.0,
                "cache_hit_ratio_min": 1.0,
                "cache_hit_ratio_max": 1.0,
                "cache_temperature_counts": {"hot": 20},
                "query_count": 20,
                "source": "measured_per_query",
            },
        ]
    )
    runner.serial_search_runner = SimpleNamespace(
        last_search_telemetry={
            "cache_temperature": "hot",
            "cache_hit_ratio": 1.0,
            "cache_hit_ratio_min": 1.0,
            "cache_hit_ratio_max": 1.0,
            "cache_temperature_counts": {"hot": 5},
            "query_count": 5,
            "source": "measured_per_query",
        }
    )
    monkeypatch.setattr(runner, "_init_search_runners", lambda: None)
    monkeypatch.setattr(
        runner,
        "_conc_search",
        lambda: (3000.0, [80, 80], [2600.0, 3000.0], [0.2, 0.1], [0.1, 0.05], [0.05, 0.03], [0.02, 0.01]),
    )
    monkeypatch.setattr(runner, "_serial_search", lambda: (0.91, 0.91, 0.02, 0.015, 0.01, {}, {}))

    metric = runner._run_perf_case(drop_old=False)
    tc = metric.additional_parameters["turbopuffer_cache"]
    assert tc["cache_temperature"] == "hot"
    assert tc["cache_hit_ratio"] == 1.0
    assert len(tc["concurrent_windows"]) == 2
    assert tc["concurrent_windows"][0]["cache_temperature"] == "warm"
    assert tc["concurrent_windows"][1]["qps"] == 3000.0
    assert tc["serial"]["query_count"] == 5


def test_serial_search_runner_captures_turbopuffer_cache_telemetry() -> None:
    from contextlib import contextmanager

    from vectordb_bench.backend.runner.serial_runner import SerialSearchRunner

    class FakeNamespace:
        def __init__(self):
            self.with_raw_response = SimpleNamespace(query=self._raw_query)

        def _raw_query(self, **_kwargs):
            return SimpleNamespace(
                http_response=SimpleNamespace(
                    content=b'{"rows": [{"id": 1}], "performance": {"cache_temperature": "hot", "cache_hit_ratio": 1.0}}'
                )
            )

    db = object.__new__(TurboPuffer)
    db.namespace = "laion100m"
    db.consistency_level = "eventual"
    db.expr = None
    db._vector_field = "vector"
    db._scalar_payload_label_field = "label"
    db.multitenant_namespace_prefix = "mt_"
    db._ns_cache = {"laion100m": FakeNamespace()}
    db.db_case_config = turbopuffer_client.TurboPufferIndexConfig(metric_type=MetricType.L2)
    db.init = contextmanager(lambda: (yield))
    db.prepare_filter = lambda _f: None

    runner = SerialSearchRunner(db=db, test_data=[[0.1, 0.2]], ground_truth=[[1]], k=1)
    _res, telemetry = runner._search_with_telemetry((runner.test_data, runner.ground_truth))
    assert telemetry == {
        "cache_temperature": "hot",
        "cache_hit_ratio": 1.0,
        "cache_hit_ratio_min": 1.0,
        "cache_hit_ratio_max": 1.0,
        "cache_temperature_counts": {"hot": 1},
        "query_count": 1,
        "source": "measured_per_query",
    }


def test_turbopuffer_cli_accepts_cold_disable_cache(monkeypatch: MonkeyPatch) -> None:
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(turbopuffer_cli, "run", fake_run)

    result = CliRunner().invoke(
        turbopuffer_cli.TurboPuffer,
        [
            "--skip-drop-old",
            "--skip-load",
            "--case-type",
            "CloudColdLatencyCase",
            "--api-key",
            "secret",
            "--region",
            "aws-us-west-2",
            "--namespace",
            "rebench2612_laion100m_st",
            "--cold-disable-cache",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured["db_case_config"].cold_disable_cache is True
