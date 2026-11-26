"""테스트용 합성 케이스 (RCAEval RE2 디렉터리 형식).

frontend → checkoutservice → paymentservice 로 이어지는 호출 구조에서
장애 기준 시각 이후 checkoutservice 의 CPU 사용량·자체 처리 시간·오류 로그가 늘어난다.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

INJECT = 1_700_000_000
SERVICES = ("frontend", "checkoutservice", "paymentservice")
ROOT = "checkoutservice"


def write_case(base: str, name: str = f"re2ob_{ROOT}_cpu_1", with_logs: bool = True, with_traces: bool = True, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    path = os.path.join(base, name)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "inject_time.txt"), "w") as f:
        f.write(str(INJECT))

    # 메트릭: 1초 간격, 장애 기준 전후 12분
    t = np.arange(INJECT - 720, INJECT + 720)
    after = t >= INJECT
    cols = {"time": t}
    for svc in SERVICES:
        cpu = rng.normal(0.30, 0.02, len(t))
        if svc == ROOT:
            cpu[after] += 0.60
        lat = rng.normal(50, 3, len(t))
        if svc in ("frontend", ROOT):
            lat[after] += 40
        cols[f"{svc}_cpu"] = cpu
        cols[f"{svc}_mem"] = rng.normal(500, 5, len(t))
        cols[f"{svc}_latency-90"] = lat
    pd.DataFrame(cols).to_parquet(os.path.join(path, "metrics.parquet"))

    if with_logs:
        rows = []
        for sec in range(INJECT - 720, INJECT + 720, 2):
            for svc in SERVICES:
                rows.append((sec, svc, f"INFO handled request id={rng.integers(1e6)} in {rng.integers(5, 40)} ms"))
            if sec >= INJECT:
                rows.append((sec, ROOT, "ERROR cpu throttled while processing order"))
        pd.DataFrame(rows, columns=["timestamp", "container_name", "message"]).to_parquet(os.path.join(path, "logs.parquet"))

    if with_traces:
        spans = []
        for i, sec in enumerate(range(INJECT - 720, INJECT + 720, 3)):
            tid, start = f"t{i}", sec * 1_000_000
            slow = 4.0 if sec >= INJECT else 1.0
            pay = rng.uniform(5_000, 8_000)
            chk_self = rng.uniform(10_000, 15_000) * slow
            chk = chk_self + pay + 1_000
            fe = chk + rng.uniform(3_000, 5_000) + 1_000
            spans += [
                (tid, f"{tid}a", None, "frontend", "GET /checkout", start, fe, 200),
                (tid, f"{tid}b", f"{tid}a", "frontend", "POST checkout", start, chk + 1_000, 200),
                (tid, f"{tid}c", f"{tid}b", ROOT, "PlaceOrder", start, chk, 200),
                (tid, f"{tid}d", f"{tid}c", ROOT, "POST charge", start, pay + 1_000, 200),
                (tid, f"{tid}e", f"{tid}d", "paymentservice", "Charge", start, pay, 200),
            ]
        cols = ["traceID", "spanID", "parentSpanID", "serviceName", "operationName", "startTime", "duration", "statusCode"]
        pd.DataFrame(spans, columns=cols).to_parquet(os.path.join(path, "traces.parquet"))
    return path


@pytest.fixture
def case_dir(tmp_path):
    return write_case(str(tmp_path))


@pytest.fixture
def data_dir(tmp_path):
    write_case(str(tmp_path), seed=0)
    write_case(str(tmp_path), name=f"re2ob_{ROOT}_cpu_2", seed=1)
    return str(tmp_path)
