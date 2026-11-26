from mso_rca.align import n_bins, parse_case
from mso_rca.tracefeat import extract_trace, load_spans

from conftest import ROOT, write_case


def test_exclusive_time_subtracts_child_calls(case_dir):
    t = load_spans(parse_case(case_dir))
    server = t[(t["svc"] == ROOT) & ~t["is_client"]].iloc[0]
    client = t[(t["svc"] == ROOT) & t["is_client"]].iloc[0]
    assert server["excl"] == server["duration"] - client["duration"]
    assert client["callee"] == "paymentservice"


def test_extract_trace_features_and_graph(case_dir):
    sd = extract_trace(parse_case(case_dir))
    assert sd.available
    assert {(a, b) for a, b, _ in sd.edges} == {("frontend", ROOT), (ROOT, "paymentservice")}
    kinds = {(f.service, f.kind) for f in sd.features}
    assert (ROOT, "trace_self") in kinds and ("frontend->" + ROOT, "trace_edge") in kinds
    self_t = next(f for f in sd.features if f.service == ROOT and f.kind == "trace_self")
    half = n_bins() // 2
    assert self_t.series[half:].mean() > 2 * self_t.series[:half].mean()


def test_missing_traces_is_unavailable(tmp_path):
    path = write_case(str(tmp_path), with_traces=False)
    assert not extract_trace(parse_case(path)).available
