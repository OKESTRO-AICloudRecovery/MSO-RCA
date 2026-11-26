import math

from mso_rca.align import parse_case
from mso_rca.fusion import EXTRACTORS, SOURCE_WEIGHT, analyze, analyze_case

from conftest import ROOT


def test_root_cause_ranked_first_for_each_mode(case_dir):
    case = parse_case(case_dir)
    for sources in (("metric",), ("metric", "log"), ("metric", "log", "trace")):
        res = analyze_case(case, sources)
        assert res.top(1) == [ROOT], (sources, res.ranking)
        assert res.sources_used == list(sources)


def test_trace_adds_call_graph(case_dir):
    res = analyze_case(parse_case(case_dir), ("metric", "log", "trace"))
    assert res.graph_edges == 2 and f"frontend->{ROOT}" in res.edge_z
    assert any(e.source == "trace" for e in res.evidence[ROOT])


def test_score_is_weighted_sum(case_dir):
    case = parse_case(case_dir)
    data = {s: EXTRACTORS[s](case) for s in ("metric", "log")}
    both = dict(analyze(data).ranking)
    m = dict(analyze({"metric": data["metric"]}).ranking)
    lg = dict(analyze({"log": data["log"]}).ranking)
    assert SOURCE_WEIGHT["log"] == 0.5
    assert math.isclose(both[ROOT], m[ROOT] + lg[ROOT], rel_tol=1e-9)


def test_refine_hook_reorders(case_dir):
    case = parse_case(case_dir)
    data = {s: EXTRACTORS[s](case) for s in ("metric",)}

    def boost_payment(score, res):
        score = dict(score)
        score["paymentservice"] = max(score.values()) + 1.0
        return score

    assert analyze(data, refine=boost_payment).top(1) == ["paymentservice"]
