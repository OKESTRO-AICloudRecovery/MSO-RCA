"""케이스별 데이터 유형 로딩(캐시 포함)과 병렬 실행."""
from __future__ import annotations

import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Iterable, List, Optional, Tuple

from .align import CaseInfo, SourceData
from .fusion import EXTRACTORS

CACHE_VERSION = "v2"


def _cache_path(cache_dir: str, case: CaseInfo, source: str) -> str:
    return os.path.join(cache_dir, CACHE_VERSION, case.name, source + ".pkl")


def load_source(case: CaseInfo, source: str, cache_dir: Optional[str]) -> SourceData:
    """데이터 유형 하나를 읽어 특징으로 변환 (캐시가 있으면 재사용)."""
    if cache_dir:
        p = _cache_path(cache_dir, case, source)
        if os.path.exists(p):
            with open(p, "rb") as f:
                return pickle.load(f)
    sd = EXTRACTORS[source](case)
    if cache_dir:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(sd, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, p)
    return sd


def load_case_sources(case: CaseInfo, sources: Iterable[str], cache_dir: Optional[str]) -> Dict[str, SourceData]:
    return {s: load_source(case, s, cache_dir) for s in sources}


def _worker(args: Tuple[CaseInfo, Tuple[str, ...], Optional[str]]):
    case, sources, cache_dir = args
    return case.name, load_case_sources(case, sources, cache_dir)


def load_all(cases: List[CaseInfo], sources: Tuple[str, ...], cache_dir: Optional[str],
             workers: int = 4, progress=None, on_case=None) -> Dict[str, Dict[str, SourceData]]:
    """케이스별 데이터 적재. on_case(name, data)는 케이스 하나가 적재될 때마다 호출된다(케이스 순서대로)."""
    out = {}
    jobs = [(c, sources, cache_dir) for c in cases]
    if workers <= 1:
        results = (_worker(j) for j in jobs)
        for i, (name, data) in enumerate(results, 1):
            out[name] = data
            if on_case:
                on_case(name, data)
            if progress:
                progress(i, len(jobs), name)
        return out
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (name, data) in enumerate(ex.map(_worker, jobs), 1):
            out[name] = data
            if on_case:
                on_case(name, data)
            if progress:
                progress(i, len(jobs), name)
    return out
