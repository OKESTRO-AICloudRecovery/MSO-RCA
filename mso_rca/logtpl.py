"""로그 템플릿 추출 및 신규 로그 패턴 탐지 모듈.

로그 한 줄을 가변 값(문자열 리터럴·UUID·IP·숫자)을 가린 템플릿으로 바꾸고, 정상 구간에서 만든 템플릿
어휘에 없던 형태의 로그(재시작·신규 오류 메시지 등)를 "신규 템플릿"으로 센다. 오류 키워드 줄 수와 함께
서비스별 시계열 특징으로 돌려준다. 한정된 컨텍스트에서 대용량 로그를 요약해 LLM에 전달하기 위한 전처리이기도 하다.
"""
from __future__ import annotations

import os
import re
from collections import Counter
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from .align import BIN_SEC, EXCLUDED_SERVICES, WINDOW_SEC, CaseInfo, Feature, SourceData, bin_index, normalize_service, to_series

# 장애 징후 키워드 (레벨 표기 + 메시지 내용)
LOG_ERROR_PATTERN = re.compile(
    r"\b(?:ERROR|WARN|WARNING|FATAL|SEVERE)\b|exception|error|fail|timeout|timed out|"
    r"refused|unavailable|deadline|reset by peer|broken pipe",
    re.I,
)

# 로그 머리말(시각·레벨·스레드·로거) 정리 + 가변 값 마스킹
_LOG_PREFIX = re.compile(r"^\s*\d{4}-\d\d-\d\d[ T][\d:.,]+\s+(\w+)\s+\d+\s+---\s+\[[^\]]*\]\s+(\S+)\s*:\s*")
_LOG_MASKS = [
    (re.compile(r"\"[^\"]*\"|'[^']*'"), "<STR>"),
    (re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), "<UUID>"),
    (re.compile(r"\b\d+\.\d+\.\d+\.\d+(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\S*\d\S*"), "<*>"),
]
TEMPLATE_TOKENS = 14  # 템플릿 길이 상한(토큰)


def log_template(message: str) -> str:
    """로그 메시지 → 가변 값을 가린 템플릿 문자열."""
    m = str(message)
    p = _LOG_PREFIX.match(m)
    if p:
        m = p.group(1) + " " + p.group(2) + ": " + m[p.end():]
    for pat, rep in _LOG_MASKS:
        m = pat.sub(rep, m)
    return " ".join(m.split()[:TEMPLATE_TOKENS])


def template_counts(messages: Iterable[str]) -> Counter:
    """메시지 묶음의 템플릿별 빈도 (LLM 입력용 로그 압축 요약에 사용)."""
    return Counter(log_template(m) for m in messages)


def compress_log(messages: Iterable[str], top: int = 20) -> List[Tuple[str, int]]:
    """빈도 상위 템플릿만 남긴 압축 표현 [(템플릿, 건수)] — 오류 키워드 템플릿을 우선한다."""
    c = template_counts(messages)
    err = [(t, n) for t, n in c.most_common() if LOG_ERROR_PATTERN.search(t)]
    rest = [(t, n) for t, n in c.most_common() if not LOG_ERROR_PATTERN.search(t)]
    return (err + rest)[:top]


def extract_log(case: CaseInfo) -> SourceData:
    path = os.path.join(case.path, "logs.parquet")
    if not os.path.exists(path):
        return SourceData("log", False)
    df = pd.read_parquet(path, columns=["timestamp", "container_name", "message"])
    if df.empty:
        return SourceData("log", False)
    df = df.dropna(subset=["timestamp", "container_name"])
    df["bin"] = bin_index(df["timestamp"].to_numpy(dtype=np.int64), case.inject_time)
    df = df[df["bin"] >= 0]
    df["key"] = df["container_name"].map(normalize_service)
    msg = df["message"].fillna("").astype(str)
    df["is_err"] = msg.str.contains(LOG_ERROR_PATTERN)

    # 신규 템플릿: 기준 어휘에 없던 형태의 로그.
    #   정상 구간 후반 bin 은 정상 구간 전반 어휘 기준, 이상 구간 bin 은 정상 구간 전체 어휘 기준.
    #   정상 구간 전반 bin 은 어휘 구축용이므로 시계열에서 결측(NaN) 처리.
    half = WINDOW_SEC // BIN_SEC
    key_tpl = df["key"] + "\x00" + msg.map(log_template)
    b = df["bin"].to_numpy()
    in_first = key_tpl.isin(key_tpl[b < half // 2].unique()).to_numpy()
    in_normal = key_tpl.isin(key_tpl[b < half].unique()).to_numpy()
    df["is_new"] = np.where(b >= half, ~in_normal, np.where(b >= half // 2, ~in_first, False))

    counts = df.groupby(["key", "bin"]).agg(n=("is_err", "size"), e=("is_err", "sum"), new=("is_new", "sum")).reset_index()
    total = to_series(counts, "n", fill=0.0)
    errors = to_series(counts, "e", fill=0.0)
    novel = to_series(counts, "new", fill=0.0)

    feats = []
    for svc in total:
        if svc in EXCLUDED_SERVICES:
            continue
        nv = novel[svc].copy()
        nv[: half // 2] = np.nan
        feats.append(Feature("log", svc, "log_error", f"{svc}_log_error", errors[svc]))
        feats.append(Feature("log", svc, "log_new_template", f"{svc}_log_new_template", nv))
    return SourceData("log", True, feats, sorted(total),
                      {"lines": int(len(df)), "error_lines": int(df["is_err"].sum()),
                       "templates": int(key_tpl.nunique()),
                       "new_template_lines": int(df.loc[df["bin"] >= half, "is_new"].sum())})
