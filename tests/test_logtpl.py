import numpy as np

from mso_rca.align import n_bins, parse_case
from mso_rca.logtpl import compress_log, extract_log, log_template

from conftest import ROOT, write_case


def test_log_template_masks_variables():
    a = log_template('INFO user "kim" from 10.0.0.12:8080 took 35 ms id=8f14e45f-ceea-467f-a0e6-ba4a5d0d1b2c')
    b = log_template('INFO user "lee" from 10.0.0.99:9090 took 7 ms id=1b2c3d4e-0000-1111-2222-333344445555')
    assert a == b
    assert "<STR>" in a and "<IP>" in a


def test_compress_log_puts_errors_first():
    msgs = ["INFO ok 1", "INFO ok 2", "INFO ok 3", "ERROR db connection refused"]
    top = compress_log(msgs, top=2)
    assert top[0][0].startswith("ERROR") and top[1] == ("INFO ok <*>", 3)


def test_extract_log_finds_new_error_template(case_dir):
    sd = extract_log(parse_case(case_dir))
    assert sd.available and sd.stats["error_lines"] > 0 and sd.stats["new_template_lines"] > 0
    half = n_bins() // 2
    err = next(f for f in sd.features if f.service == ROOT and f.kind == "log_error")
    new = next(f for f in sd.features if f.service == ROOT and f.kind == "log_new_template")
    assert err.series[:half].sum() == 0 and err.series[half:].sum() > 0
    assert np.isnan(new.series[: half // 2]).all() and np.nansum(new.series[half:]) > 0


def test_missing_logs_is_unavailable(tmp_path):
    path = write_case(str(tmp_path), with_logs=False)
    assert not extract_log(parse_case(path)).available
