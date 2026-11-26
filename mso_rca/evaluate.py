"""근본 원인 서비스 순위 평가 지표 (RCAEval 정의와 동일).

AC@k  : 상위 k개 안에 실제 근본 원인 서비스가 포함된 케이스 비율
Avg@5 : (AC@1 + AC@2 + AC@3 + AC@4 + AC@5) / 5
"""
from __future__ import annotations

from typing import Dict, List, Sequence

FAULTS = ("cpu", "mem", "disk", "socket", "delay", "loss")


def rank_of(ranking: Sequence[str], answer: str) -> int:
    """정답 순위 (1부터), 없으면 0."""
    for i, s in enumerate(ranking, 1):
        if s == answer:
            return i
    return 0


def summarize(rows: List[Dict]) -> Dict[str, float]:
    """rows: [{'rank': int, ...}] → AC@1, AC@3, AC@5, Avg@5."""
    n = len(rows)
    if n == 0:
        return {"n": 0, "AC@1": 0.0, "AC@3": 0.0, "AC@5": 0.0, "Avg@5": 0.0}
    ac = {}
    for k in range(1, 6):
        ac[k] = sum(1 for r in rows if 0 < r["rank"] <= k) / n
    return {
        "n": n,
        "AC@1": ac[1],
        "AC@3": ac[3],
        "AC@5": ac[5],
        "Avg@5": sum(ac.values()) / 5,
    }


def group_summary(rows: List[Dict], key: str) -> Dict[str, Dict[str, float]]:
    groups: Dict[str, List[Dict]] = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    return {g: summarize(v) for g, v in groups.items()}
