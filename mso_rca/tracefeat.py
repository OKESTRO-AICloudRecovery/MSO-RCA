"""분산 트레이스 배타 시간·호출 구간 특징 추출 모듈.

스팬의 부모/자식 관계로 서비스 자체 처리 시간(배타 시간: 하위 호출 대기 시간을 뺀 값), 서비스 간 호출 구간
지연(클라이언트 스팬 − 서버 스팬), 오류 스팬 비율을 계산하고, 호출 관계(caller → callee) 그래프를 복원한다.
"""
from __future__ import annotations

import os
import re
from typing import Optional

import numpy as np
import pandas as pd

from .align import CaseInfo, Feature, SourceData, bin_index, ffill, normalize_service, to_series

# 헬스체크·텔레메트리 전송 스팬은 업무 트래픽이 아니므로 제외
NOISE_OPERATION = re.compile(r"Health/Check|TraceService/Export", re.I)
OK_STATUS = {0, 200, 201, 204, 302}


def load_spans(case: CaseInfo) -> Optional[pd.DataFrame]:
    """스팬 표 + 부모/자식 관계로 계산한 배타 시간(exclusive time)."""
    path = os.path.join(case.path, "traces.parquet")
    if not os.path.exists(path):
        return None
    cols = ["traceID", "spanID", "parentSpanID", "serviceName", "operationName", "startTime", "duration", "statusCode"]
    t = pd.read_parquet(path, columns=cols)
    if t.empty:
        return None
    t = t.dropna(subset=["spanID", "serviceName", "startTime", "duration"])
    t["svc"] = t["serviceName"].map(normalize_service)
    t["sec"] = (t["startTime"].astype("int64") // 1_000_000).to_numpy()
    t["duration"] = t["duration"].astype("float64")

    # 부모 스팬 정보 결합 (traceID + spanID 기준)
    parent = t[["traceID", "spanID", "svc"]].rename(columns={"spanID": "parentSpanID", "svc": "p_svc"})
    t = t.merge(parent.drop_duplicates(["traceID", "parentSpanID"]), on=["traceID", "parentSpanID"], how="left")

    # 자식 스팬 합계와 '다른 서비스 자식(callee)' 여부
    child = t.dropna(subset=["parentSpanID"])
    csum = child.groupby(["traceID", "parentSpanID"])["duration"].sum().rename("child_sum")
    cross = child[child["p_svc"].notna() & (child["p_svc"] != child["svc"])]
    csvc = cross.groupby(["traceID", "parentSpanID"])["svc"].first().rename("callee")
    key = pd.MultiIndex.from_frame(t[["traceID", "spanID"]])
    t["child_sum"] = csum.reindex(key).to_numpy()
    t["callee"] = csvc.reindex(key).to_numpy()
    t["child_sum"] = t["child_sum"].fillna(0.0)
    t["excl"] = (t["duration"] - t["child_sum"]).clip(lower=0.0)
    t["is_client"] = t["callee"].notna()
    t["is_err"] = ~t["statusCode"].fillna(0).astype("int64").isin(OK_STATUS)
    t["noise"] = t["operationName"].fillna("").str.contains(NOISE_OPERATION)
    return t


def extract_trace(case: CaseInfo) -> SourceData:
    t = load_spans(case)
    if t is None:
        return SourceData("trace", False)
    n_spans = len(t)
    t = t[~t["noise"]].copy()
    t["bin"] = bin_index(t["sec"].to_numpy(), case.inject_time)
    t = t[t["bin"] >= 0]

    feats = []

    # (1) 서비스 자체 처리 시간: 하위 호출 대기 시간을 뺀 배타 시간 (클라이언트 스팬 제외)
    own = t[~t["is_client"]]
    g = own.assign(key=own["svc"]).groupby(["key", "bin"])["excl"].mean().reset_index()
    for svc, arr in to_series(g, "excl").items():
        feats.append(Feature("trace", svc, "trace_self", f"{svc}_self_time", ffill(arr)))

    # (2) 서비스 간 호출 구간 지연: 클라이언트 스팬 − 서버 스팬 (네트워크·큐 지연)
    cl = t[t["is_client"]]
    g = cl.assign(key=cl["svc"] + "->" + cl["callee"]).groupby(["key", "bin"])["excl"].mean().reset_index()
    for key, arr in to_series(g, "excl").items():
        caller, callee = key.split("->", 1)
        feats.append(Feature("trace", caller + "->" + callee, "trace_edge", f"{caller}->{callee}_call_gap", ffill(arr)))

    # (3) 오류 스팬 비율: 서버 스팬 오류는 해당 서비스, 클라이언트 스팬 오류는 호출 구간에 귀속
    g = own.assign(key=own["svc"]).groupby(["key", "bin"])["is_err"].mean().reset_index()
    for svc, arr in to_series(g, "is_err").items():
        if np.nanmax(arr) > 0:
            feats.append(Feature("trace", svc, "trace_error", f"{svc}_span_error_rate", ffill(arr)))
    g = cl.assign(key=cl["svc"] + "->" + cl["callee"]).groupby(["key", "bin"])["is_err"].mean().reset_index()
    for key, arr in to_series(g, "is_err").items():
        if np.nanmax(arr) > 0:
            feats.append(Feature("trace", key, "trace_edge_error", f"{key}_call_error_rate", ffill(arr)))

    # 호출 그래프 (caller → callee, 호출 수)
    edges = cl.groupby(["svc", "callee"]).size().reset_index(name="n")
    edge_list = [(r.svc, r.callee, int(r.n)) for r in edges.itertuples(index=False)]
    services = sorted(set(t["svc"]) | set(cl["callee"]))
    return SourceData("trace", True, feats, services, {"spans": int(n_spans), "edges": len(edge_list)}, edge_list)
