import math

import numpy as np

from mso_rca.align import Feature, SourceData, n_bins, parse_case
from mso_rca.anomaly import anomaly_score, compress, robust_scale, score_source
from mso_rca.tracefeat import extract_trace

from conftest import ROOT


def _series(normal, abnormal):
    half = n_bins() // 2
    return np.array([normal] * half + [abnormal] * half, dtype=float)


def test_robust_scale_has_floors():
    flat = np.full(10, 100.0)
    assert robust_scale(flat, "cpu") == 5.0          # 정상 중앙값의 5%
    assert robust_scale(np.zeros(10), "log_error") == 1.0   # 건수 하한 1건
    assert robust_scale(np.zeros(10), "error") == 0.01      # 비율 하한 1%p


def test_anomaly_score_detects_shift():
    rng = np.random.default_rng(0)
    s = _series(0, 0) + rng.normal(0, 1, n_bins())
    s[n_bins() // 2:] += 10
    assert anomaly_score(s, "cpu") > 5
    assert abs(anomaly_score(rng.normal(0, 1, n_bins()), "cpu")) < 2


def test_compress_is_log1p_of_positive_part():
    assert compress(-3.0) == 0.0 and math.isclose(compress(math.e - 1), 1.0)


def test_score_source_groups_by_service():
    sd = SourceData("metric", True, [Feature("metric", "a", "cpu", "a_cpu", _series(1, 9)),
                                     Feature("metric", "a", "mem", "a_mem", _series(5, 5)),
                                     Feature("metric", "b", "cpu", "b_cpu", _series(1, 1))])
    ss = score_source(sd)
    assert ss.per_service["a"]["cpu"] > ss.per_service["b"]["cpu"]
    assert ss.evidence["a"][0].kind == "cpu"


def test_trace_edge_consensus(case_dir):
    ss = score_source(extract_trace(parse_case(case_dir)))
    assert f"frontend->{ROOT}" in ss.edge_z
    assert "edge_consensus" in ss.per_service[ROOT]
