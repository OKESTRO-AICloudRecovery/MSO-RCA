import csv
import json
import os

from mso_rca.cli import main
from mso_rca.evaluate import rank_of, summarize

from conftest import ROOT


def test_rank_and_summary():
    assert rank_of(["a", "b", "c"], "b") == 2 and rank_of(["a"], "z") == 0
    s = summarize([{"rank": 1}, {"rank": 3}, {"rank": 0}, {"rank": 6}])
    assert s["n"] == 4 and s["AC@1"] == 0.25 and s["AC@3"] == 0.5 and s["AC@5"] == 0.5


def test_cli_end_to_end(data_dir, tmp_path, capsys):
    out = str(tmp_path / "out")
    base = ["--data", data_dir, "--out", out]
    assert main(base + ["check"]) == 0
    for mode in ("ml", "mlt"):
        assert main(base + ["run", "--mode", mode, "--workers", "1"]) == 0
        with open(os.path.join(out, mode, "summary.json"), encoding="utf-8") as f:
            assert json.load(f)["overall"]["AC@1"] == 1.0
    with open(os.path.join(out, "mlt", "cases.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and all(r["top1"] == ROOT for r in rows)
    assert main(base + ["compare"]) == 0
    assert main(base + ["case", f"re2ob_{ROOT}_cpu_1", "--mode", "mlt"]) == 0
    with open(os.path.join(out, "case", f"re2ob_{ROOT}_cpu_1.mlt.json"), encoding="utf-8") as f:
        ctx = json.load(f)
    assert ctx["n_input_types"] == 3 and ctx["call_graph"]
    assert "근본 원인 후보 순위" in capsys.readouterr().out


def test_resolve_mode():
    import pytest
    from mso_rca import mode_label, resolve_mode
    assert resolve_mode("mlt") == ("mlt", ("metric", "log", "trace"))
    assert resolve_mode("trace,metric") == ("mt", ("metric", "trace"))
    assert resolve_mode("t") == ("t", ("trace",))
    assert mode_label("tm") == "Metric+Trace"
    for bad in ("", "x", "metric,foo"):
        with pytest.raises(ValueError):
            resolve_mode(bad)


def test_cli_custom_source_combination(data_dir, tmp_path):
    import pytest
    out = str(tmp_path / "out")
    base = ["--data", data_dir, "--out", out]
    assert main(base + ["run", "--mode", "metric,trace", "--workers", "1"]) == 0
    assert main(base + ["run", "--mode", "m", "--workers", "1"]) == 0
    with open(os.path.join(out, "mt", "summary.json"), encoding="utf-8") as f:
        s = json.load(f)
    assert s["mode"] == "mt" and s["input_types"] == ["Metric", "Trace"]
    assert main(base + ["compare", "--a", "m", "--b", "mt"]) == 0
    with pytest.raises(SystemExit):
        main(base + ["run", "--mode", "xyz"])
