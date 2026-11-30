"""MSO-RCA: Multi-Source Observability Root Cause Analysis.

메트릭(Metric)·로그(Log)·트레이스(Trace) 관측 데이터를 함께 입력받아
마이크로서비스 장애의 근본 원인 서비스를 추론한다.
"""

__version__ = "2.0.0"

SOURCES = ("metric", "log", "trace")
SOURCE_LABEL = {"metric": "Metric", "log": "Log", "trace": "Trace"}

MODES = {
    "ml": ("metric", "log"),
    "mlt": ("metric", "log", "trace"),
}
MODE_LABEL = {"ml": "Metric+Log", "mlt": "Metric+Log+Trace"}
SOURCE_KEY = {"metric": "m", "log": "l", "trace": "t"}


def resolve_mode(mode: str):
    """입력 데이터 유형 조합 → (모드 키, 데이터 유형 튜플).

    'ml', 'mlt', 'mt', 't' 처럼 m·l·t 글자 조합이나 'metric,trace' 처럼 유형 이름 목록을 받는다.
    모드 키는 SOURCES 순서의 글자 조합(예: 'trace,metric' → 'mt')이라 결과 디렉터리 이름으로 쓴다.
    """
    m = str(mode).strip().lower()
    if "," in m or m in SOURCES:
        names = [x.strip() for x in m.split(",") if x.strip()]
        bad = [x for x in names if x not in SOURCES]
        if bad or not names:
            raise ValueError(f"알 수 없는 데이터 유형: {bad or mode!r} (사용 가능: {', '.join(SOURCES)})")
        chosen = set(names)
    else:
        letters = {v: k for k, v in SOURCE_KEY.items()}
        if not m or any(c not in letters for c in m):
            raise ValueError(f"알 수 없는 모드: {mode!r} (예: ml, mlt, mt, t 또는 metric,trace)")
        chosen = {letters[c] for c in m}
    sources = tuple(s for s in SOURCES if s in chosen)
    return "".join(SOURCE_KEY[s] for s in sources), sources


def mode_label(mode: str) -> str:
    """모드 → 'Metric+Trace' 같은 표시 이름."""
    _, sources = resolve_mode(mode)
    return "+".join(SOURCE_LABEL[s] for s in sources)
