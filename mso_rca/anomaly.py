"""강건 통계 기반 관측 특징 이상 점수 산출 모듈.

정상 구간의 중앙값과 사분위범위(IQR)로 척도를 잡고 이상 구간의 강건 z-점수를 계산한다. 단발성 스파이크에
흔들리지 않도록 이상 구간 z의 상위 4분위(75백분위) 값을 그 특징의 이상 점수로 쓴다. 데이터 유형 하나의
특징 전체를 서비스별·종류별 점수와 근거 목록으로 집계한다.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .align import SourceData, n_bins

QUANTILE = 0.75   # 이상 구간 z-점수 집계 백분위
REL_FLOOR = 0.05  # 척도 하한: 정상 구간 중앙값의 5%

COUNT_KINDS = {"log_error", "log_new_template"}            # 척도 하한 1건
RATE_KINDS = {"error", "trace_error", "trace_edge_error"}  # 척도 하한 1%p
EDGE_KINDS = {"trace_edge", "trace_edge_error"}

KIND_LABEL = {
    "cpu": "CPU 사용량", "mem": "메모리 사용량", "diskio": "디스크 I/O", "socket": "소켓 수",
    "workload": "요청량", "latency-50": "응답지연 p50", "latency-90": "응답지연 p90", "error": "오류 수",
    "log_error": "오류 로그 수", "log_new_template": "신규 로그 템플릿 수",
    "trace_self": "스팬 자체 처리시간", "trace_error": "스팬 오류율",
    "trace_edge": "호출 구간 지연", "trace_edge_error": "호출 구간 오류율",
    "edge_consensus": "연결 호출 구간 지연(평균)",
}


@dataclass
class Evidence:
    source: str
    service: str
    kind: str
    name: str
    z: float


@dataclass
class SourceScores:
    """데이터 유형 하나의 집계 결과."""
    source: str
    per_service: Dict[str, Dict[str, float]] = field(default_factory=dict)  # service → kind → z
    edge_z: Dict[str, float] = field(default_factory=dict)                  # "caller->callee" → z
    evidence: Dict[str, List[Evidence]] = field(default_factory=dict)


def robust_scale(normal: np.ndarray, kind: str) -> float:
    """정상 구간의 강건 척도 (IQR/1.349, 없으면 표준편차) 에 종류별 하한을 적용한다."""
    med = float(np.median(normal))
    q75, q25 = np.percentile(normal, [75, 25])
    scale = (q75 - q25) / 1.349
    if scale <= 0:
        scale = float(np.std(normal))
    floor = 1.0 if kind in COUNT_KINDS else 0.01 if kind in RATE_KINDS else 1e-9
    return max(scale, REL_FLOOR * abs(med), floor)


def anomaly_score(series: np.ndarray, kind: str, quantile: float = QUANTILE) -> float:
    """정상 구간 대비 이상 구간의 강건 z-점수 (상위 4분위)."""
    nn = n_bins() // 2
    normal = series[:nn]
    normal = normal[~np.isnan(normal)]
    abnormal = series[nn:]
    if len(normal) == 0:
        return 0.0
    med = float(np.median(normal))
    z = (abnormal - med) / robust_scale(normal, kind)
    return float(np.nanquantile(z, quantile))


def compress(z: float) -> float:
    """g(z) = ln(1 + z): 큰 z의 영향을 눌러 데이터 유형 간 융합이 가능하게 한다."""
    return math.log1p(max(z, 0.0))


def score_source(sd: SourceData) -> SourceScores:
    """데이터 유형 하나의 특징 전체 → 서비스별 종류별 최대 z, 호출 구간 z, 근거 목록."""
    per: Dict[str, Dict[str, float]] = defaultdict(dict)
    ez: Dict[str, float] = defaultdict(float)
    evidence: Dict[str, List[Evidence]] = defaultdict(list)
    for f in sd.features:
        z = anomaly_score(f.series, f.kind)
        if f.kind in EDGE_KINDS:
            ez[f.service] = max(ez[f.service], z)
        else:
            per[f.service][f.kind] = max(per[f.service].get(f.kind, -math.inf), z)
        evidence[f.service].append(Evidence(sd.source, f.service, f.kind, f.name, z))
    if sd.source == "trace":
        # 호출 구간 합의 점수: 구간 양끝 서비스에 평균 반영
        incident: Dict[str, List[float]] = defaultdict(list)
        for key, z in ez.items():
            caller, callee = key.split("->", 1)
            incident[caller].append(z)
            incident[callee].append(z)
        for svc, zs in incident.items():
            per[svc]["edge_consensus"] = float(np.mean(zs))
            evidence[svc].append(Evidence("trace", svc, "edge_consensus", f"{svc}_incident_call_gap", per[svc]["edge_consensus"]))
    for svc in evidence:
        evidence[svc].sort(key=lambda e: -e.z)
    return SourceScores(sd.source, dict(per), dict(ez), dict(evidence))
