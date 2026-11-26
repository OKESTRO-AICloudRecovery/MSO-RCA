"""이종 관측 데이터 가중 융합 근본원인 순위 모듈.

단계
  1. 데이터 유형별 이상 점수 집계 (anomaly.score_source)
  2. 서비스별 최대 이상 점수를 g(z) = ln(1 + z) 로 변환
  3. 데이터 유형별 가중합으로 융합 → 점수 내림차순이 근본 원인 후보 순위

트레이스를 입력하면 복원한 호출 그래프(caller → callee)와 호출 구간 이상 점수를 결과에 함께 담는다.
호출 그래프를 이용한 점수 후처리는 ``refine`` 인자로 끼워 넣을 수 있다.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from .align import CaseInfo, SourceData, extract_metric
from .anomaly import Evidence, compress, score_source
from .logtpl import extract_log
from .tracefeat import extract_trace

EXTRACTORS = {"metric": extract_metric, "log": extract_log, "trace": extract_trace}

# 데이터 유형별 융합 가중치 (전 데이터셋 공통 고정값)
SOURCE_WEIGHT = {"metric": 1.0, "log": 0.5, "trace": 1.0}


@dataclass
class RCAResult:
    ranking: List[Tuple[str, float]]
    sources_used: List[str]
    evidence: Dict[str, List[Evidence]] = field(default_factory=dict)  # 서비스별 근거 (z 내림차순)
    edges: List[Tuple[str, str, int]] = field(default_factory=list)    # 호출 그래프 (caller, callee, 호출 수)
    edge_z: Dict[str, float] = field(default_factory=dict)            # "caller->callee" → 호출 구간 이상 점수

    @property
    def graph_edges(self) -> int:
        return len(self.edges)

    def top(self, k: int = 5) -> List[str]:
        return [s for s, _ in self.ranking[:k]]


# 후처리 함수: (서비스별 융합 점수, 중간 결과) → 새 점수
Refiner = Callable[[Dict[str, float], RCAResult], Dict[str, float]]


def fuse(sources: Dict[str, SourceData]) -> RCAResult:
    """데이터 유형별 특징 → 서비스별 융합 점수와 근거 (순위는 점수 내림차순)."""
    score: Dict[str, float] = defaultdict(float)
    evidence: Dict[str, List[Evidence]] = defaultdict(list)
    edges: List[Tuple[str, str, int]] = []
    edge_z: Dict[str, float] = {}
    used = []

    for src, sd in sources.items():
        if not sd.available:
            continue
        used.append(src)
        w = SOURCE_WEIGHT[src]
        ss = score_source(sd)
        for svc, evs in ss.evidence.items():
            evidence[svc].extend(evs)
        if src == "trace":
            edges = list(sd.edges)
            edge_z = dict(ss.edge_z)
        for svc, kinds in ss.per_service.items():
            score[svc] += w * compress(max(list(kinds.values()) + [0.0]))

    for svc in evidence:
        evidence[svc].sort(key=lambda e: -e.z)
    ranking = sorted(score.items(), key=lambda kv: -kv[1])
    return RCAResult(ranking, used, dict(evidence), edges, edge_z)


def analyze(sources: Dict[str, SourceData], refine: Optional[Refiner] = None) -> RCAResult:
    """융합 점수로 근본 원인 순위를 매긴다. refine 이 있으면 그 결과 점수로 다시 정렬한다."""
    res = fuse(sources)
    if refine is not None:
        score = refine(dict(res.ranking), res)
        res.ranking = sorted(score.items(), key=lambda kv: -kv[1])
    return res


def analyze_case(case: CaseInfo, sources: Iterable[str] = ("metric", "log", "trace"),
                 refine: Optional[Refiner] = None) -> RCAResult:
    """케이스 디렉터리에서 데이터 유형을 읽어 바로 분석한다."""
    return analyze({s: EXTRACTORS[s](case) for s in sources}, refine)
