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
