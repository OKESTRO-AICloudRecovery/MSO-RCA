"""관측 데이터 시간 정렬 및 구간화 모듈.

메트릭·로그·트레이스처럼 시각 체계와 해상도가 서로 다른 관측 데이터를 장애 기준 시각(주입 또는 감지 시각)을
중심으로 같은 시간 구간(bin)에 정렬한다. 정렬된 시계열의 앞 절반은 정상 구간, 뒤 절반은 이상 구간이다.

    정상 구간  [기준 - WINDOW_SEC, 기준)
    이상 구간  [기준, 기준 + WINDOW_SEC)

케이스 디렉터리 구조 (RCAEval RE2 형식)
    {suite}{system}_{service}_{fault}_{rep}/
        inject_time.txt   장애 기준 시각(Unix 초)
        metrics.parquet   time + {service}_{metric} 열 (1초 간격)
        logs.parquet      timestamp, container_name, message
        traces.parquet    traceID, spanID, parentSpanID, serviceName, operationName,
                          startTime(us), duration(us), statusCode
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

WINDOW_SEC = 720  # 정상/이상 구간 길이 (장애 기준 시각 전후 각 12분)
BIN_SEC = 10      # 시계열 집계 간격

SYSTEMS = {"re2ob": "Online Boutique", "re2tt": "Train Ticket"}

# 서비스가 아닌 집계 대상(외부 진입점, 사이드카, 메시지 큐 등)은 후보에서 제외
EXCLUDED_SERVICES = {"frontend-external", "istio-proxy", "PassthroughCluster", "main"}


@dataclass
class Feature:
    """서비스 하나의 관측 시계열 하나."""
    source: str          # metric | log | trace
    service: str
    kind: str            # cpu, mem, log_error, trace_self, trace_edge ...
    name: str            # 원본 특징 이름 (근거 출력용)
    series: np.ndarray   # 길이 n_bins(), 앞 절반 정상 구간


@dataclass
class CaseInfo:
    name: str
    path: str
    system: str
    root_cause: str
    fault: str
    inject_time: int


@dataclass
class SourceData:
    """데이터 유형 하나에서 추출한 특징과 부가 정보."""
    source: str
    available: bool
    features: List[Feature] = field(default_factory=list)
    services: List[str] = field(default_factory=list)
    stats: Dict[str, float] = field(default_factory=dict)
    edges: List[Tuple[str, str, int]] = field(default_factory=list)  # trace 호출 그래프 (caller, callee, 호출 수)


def normalize_service(name: str) -> str:
    """데이터 유형마다 다른 서비스 표기를 하나로 통일한다."""
    name = str(name).strip()
    if name == "frontendservice":  # 트레이스 표기 → 메트릭/로그 표기
        return "frontend"
    return name


def parse_case(path: str) -> CaseInfo:
    name = os.path.basename(os.path.normpath(path))
    parts = name.split("_")
    with open(os.path.join(path, "inject_time.txt")) as f:
        inject = int(f.read().strip())
    return CaseInfo(name=name, path=path, system=parts[0],
                    root_cause=normalize_service("_".join(parts[1:-2])), fault=parts[-2], inject_time=inject)


def list_cases(data_dir: str, dataset: str = "all") -> List[CaseInfo]:
    prefixes = tuple(SYSTEMS) if dataset == "all" else (dataset,)
    cases = []
    for d in sorted(os.listdir(data_dir)):
        p = os.path.join(data_dir, d)
        if d.startswith(prefixes) and os.path.exists(os.path.join(p, "inject_time.txt")):
            cases.append(parse_case(p))
    return cases


# --------------------------------------------------------------------------- 시간 정렬 기본 연산
def n_bins() -> int:
    return 2 * (WINDOW_SEC // BIN_SEC)


def bin_index(seconds: np.ndarray, anchor: int) -> np.ndarray:
    """초 단위 시각 → 구간 번호 (0 ~ n_bins()-1). 분석 구간 밖은 -1."""
    n_half = WINDOW_SEC // BIN_SEC
    b = np.floor((np.asarray(seconds, dtype=np.float64) - anchor) / BIN_SEC).astype(np.int64) + n_half
    b[(b < 0) | (b >= 2 * n_half)] = -1
    return b


def to_series(df: pd.DataFrame, value: str, fill: float = np.nan) -> Dict[str, np.ndarray]:
    """(key, bin, value) 표 → key별 길이 n_bins() 배열."""
    out = {}
    nb = n_bins()
    for key, g in df.groupby("key", sort=False):
        arr = np.full(nb, fill, dtype=np.float64)
        arr[g["bin"].to_numpy()] = g[value].to_numpy(dtype=np.float64)
        out[key] = arr
    return out


def ffill(arr: np.ndarray) -> np.ndarray:
    """결측 구간 보간: 앞 값 채움 → 뒤 값 채움 → 0."""
    s = pd.Series(arr).ffill().bfill().fillna(0.0)
    return s.to_numpy()


def align_events(seconds: np.ndarray, anchor: int) -> np.ndarray:
    """이벤트 시각 배열을 구간별 발생 건수 시계열로 바꾼다 (로그 줄, 알람, 배포 이벤트 등)."""
    b = bin_index(np.asarray(seconds), anchor)
    out = np.zeros(n_bins(), dtype=np.float64)
    np.add.at(out, b[b >= 0], 1.0)
    return out


# --------------------------------------------------------------------------- metric
def extract_metric(case: CaseInfo) -> SourceData:
    """메트릭 표를 구간 평균으로 정렬해 서비스별 특징으로 만든다."""
    path = os.path.join(case.path, "metrics.parquet")
    if not os.path.exists(path):
        return SourceData("metric", False)
    df = pd.read_parquet(path)
    df = df.sort_values("time").set_index("time").ffill().bfill()
    b = bin_index(df.index.to_numpy(), case.inject_time)
    df = df[b >= 0]
    grouped = df.groupby(b[b >= 0]).mean()

    feats, services = [], set()
    for col in grouped.columns:
        svc, kind = col.rsplit("_", 1)
        if svc in EXCLUDED_SERVICES:
            continue
        arr = np.full(n_bins(), np.nan)
        arr[grouped.index.to_numpy()] = grouped[col].to_numpy(dtype=np.float64)
        feats.append(Feature("metric", svc, kind, col, ffill(arr)))
        services.add(svc)
    return SourceData("metric", True, feats, sorted(services), {"columns": len(feats), "rows": len(df)})
