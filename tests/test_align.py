import numpy as np

from mso_rca.align import BIN_SEC, WINDOW_SEC, align_events, bin_index, extract_metric, list_cases, n_bins, parse_case

from conftest import INJECT, ROOT, SERVICES


def test_bin_index_covers_window():
    b = bin_index(np.array([INJECT - WINDOW_SEC, INJECT - 1, INJECT, INJECT + WINDOW_SEC - 1, INJECT + WINDOW_SEC]), INJECT)
    half = WINDOW_SEC // BIN_SEC
    assert list(b) == [0, half - 1, half, 2 * half - 1, -1]
    assert n_bins() == 2 * half


def test_align_events_counts_per_bin():
    out = align_events(np.array([INJECT, INJECT + 1, INJECT + BIN_SEC]), INJECT)
    half = WINDOW_SEC // BIN_SEC
    assert out[half] == 2 and out[half + 1] == 1 and out.sum() == 3


def test_parse_and_list_cases(data_dir):
    cases = list_cases(data_dir)
    assert len(cases) == 2
    c = cases[0]
    assert c.system == "re2ob" and c.root_cause == ROOT and c.fault == "cpu" and c.inject_time == INJECT
    assert parse_case(c.path).name == c.name


def test_extract_metric(case_dir):
    sd = extract_metric(parse_case(case_dir))
    assert sd.available and set(sd.services) == set(SERVICES)
    cpu = next(f for f in sd.features if f.service == ROOT and f.kind == "cpu")
    half = n_bins() // 2
    assert cpu.series.shape == (n_bins(),)
    assert cpu.series[half:].mean() > cpu.series[:half].mean() + 0.5
