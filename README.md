# MSO-RCA

**Multi-Source Observability Root Cause Analysis** — 메트릭·로그·트레이스를 함께 읽어 마이크로서비스 장애의 근본 원인 서비스를 찾습니다.

[![CI](https://github.com/OKESTRO-AICloudRecovery/MSO-RCA/actions/workflows/ci.yml/badge.svg)](https://github.com/OKESTRO-AICloudRecovery/MSO-RCA/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)

장애가 나면 증상은 여러 서비스에서 동시에 보입니다. 원인 서비스의 CPU가 오르고, 그 서비스를 부르는 서비스들의 응답 지연이 함께 늘어납니다.
MSO-RCA는 시각 체계와 해상도가 서로 다른 세 가지 관측 데이터를 같은 시간 구간에 정렬한 뒤, 데이터 유형별 이상 점수를 융합해 원인 후보 순위를 매깁니다.
학습 없이 동작하는 통계 기반 방법이라 새 시스템에도 바로 적용할 수 있고, 순위마다 근거(어떤 특징이 얼마나 벗어났는지)를 함께 돌려줍니다.

## 처리 단계

```
 metrics.parquet ─┐  align      장애 기준 시각 전후 12분을 10초 구간으로 정렬 (앞 절반 정상, 뒤 절반 이상)
 logs.parquet    ─┼─ logtpl     로그 템플릿화, 오류 키워드 줄 수, 정상 구간에 없던 신규 템플릿 수
 traces.parquet  ─┘  tracefeat  스팬 배타 시간(자체 처리), 호출 구간 지연·오류율, 호출 그래프 복원
                         │
                     anomaly    정상 구간 중앙값·IQR 기준 강건 z-점수 (이상 구간 상위 4분위)
                         │
                     fusion     g(z) = ln(1+z) 압축 후 데이터 유형 가중합 (Metric 1.0 · Log 0.5 · Trace 1.0)
                         │
                     근본 원인 후보 순위 + 서비스별 근거 + 호출 그래프
```

## 설치

```bash
pip install git+https://github.com/OKESTRO-AICloudRecovery/MSO-RCA.git
```

Python 3.10 이상, 의존 패키지는 numpy·pandas·pyarrow 뿐입니다.

## 빠른 시작

공개 벤치마크 [RCAEval](https://github.com/phamquiluan/RCAEval) RE2(Online Boutique 90건 + Train Ticket 90건, 약 2.9 GB)를 받아 전체 케이스를 분석합니다.

```bash
scripts/download_re2.sh all ./data
python -m mso_rca --data ./data check            # 케이스 수와 관측 데이터 유형 확인
python -m mso_rca --data ./data run --mode ml    # Metric+Log
python -m mso_rca --data ./data run --mode mlt   # Metric+Log+Trace
python -m mso_rca --data ./data compare          # 두 결과 비교 (기본 ml vs mlt, --a/--b 로 지정)
python -m mso_rca --data ./data run --mode mt    # 임의 조합: m·l·t 글자 또는 --mode metric,trace
python -m mso_rca --data ./data case re2ob_checkoutservice_delay_1 --mode mlt   # 한 케이스의 근거
```

라이브러리로 쓸 때:

```python
from mso_rca.align import parse_case
from mso_rca.fusion import analyze_case

res = analyze_case(parse_case("data/re2tt_ts-travel-service_loss_1"), ("metric", "log", "trace"))
print(res.top(5))                      # 근본 원인 후보 상위 5개
print(res.evidence[res.top(1)[0]][:3]) # 1순위 서비스의 근거 (데이터 유형, 특징, z)
print(res.edges[:5])                   # 트레이스로 복원한 호출 그래프 (caller, callee, 호출 수)
```

`analyze(sources, refine=...)` 에 점수 후처리 함수를 넘기면 융합 점수를 받아 순위를 다시 매길 수 있습니다.
호출 그래프를 이용한 후처리 단계는 이후 버전에서 공개할 예정이며 같은 자리에 들어갑니다.

## RCAEval RE2 결과 (180건, 이 저장소 코드 기준)

| 입력 관측 데이터 | AC@1 | AC@3 | AC@5 | Avg@5 |
|---|---|---|---|---|
| Metric + Log | 91.1% | 97.2% | 98.3% | 95.8% |
| Metric + Log + Trace | **92.2%** | **98.9%** | **100.0%** | **98.0%** |

| 데이터셋 | Metric + Log AC@1 / Avg@5 | Metric + Log + Trace AC@1 / Avg@5 |
|---|---|---|
| RE2-OB (Online Boutique) | 92.2% / 97.8% | 91.1% / 98.2% |
| RE2-TT (Train Ticket) | 90.0% / 93.8% | 93.3% / 97.8% |

- AC@k: 상위 k개 후보 안에 실제 원인 서비스가 있는 케이스 비율, Avg@5 = (AC@1+…+AC@5)/5 (RCAEval 정의)
### 데이터 유형 조합별 결과

`--mode`로 입력 데이터 유형을 골라 각 유형의 기여를 따로 볼 수 있습니다 (같은 180건, 이 저장소 코드 기준).

| 입력 | AC@1 | AC@3 | Avg@5 |
|---|---|---|---|
| Metric | 92.2% | 97.8% | 96.3% |
| Log | 1.7% | 12.2% | 13.2% |
| Trace | 82.2% | 100.0% | 95.7% |
| Metric + Log | 91.1% | 97.2% | 95.8% |
| Metric + Trace | **93.3%** | **99.4%** | **98.4%** |
| Log + Trace | 80.0% | 98.9% | 94.7% |
| Metric + Log + Trace | 92.2% | 98.9% | 98.0% |

RE2의 로그는 오류 키워드·신규 템플릿 신호가 약해 단독으로는 원인을 거의 가리지 못하고, 트레이스는 단독으로도 상위 3위 안에 모든 원인을 넣습니다.

- 결정적 계산이라 몇 번을 돌려도 결과가 같습니다. Apple M4 Pro(8 프로세스)에서 두 모드 합쳐 약 5분.
- 트레이스를 더하면 서비스 간 전파가 큰 네트워크 지연 유형의 AC@1이 80.0% → 90.0%로 오르고, 패킷 손실 유형은 76.7% → 73.3%로 조금 낮아집니다.

## 다른 저장소와 연결

`export`는 케이스마다 근본원인 후보, 서비스별 근거(특징 종류·z), 호출 그래프를 JSONL 한 줄로 내보냅니다.
형식이 [incident-retriever](https://github.com/OKESTRO-AICloudRecovery/incident-retriever)의 사례 모음과
[rca-reasoning](https://github.com/OKESTRO-AICloudRecovery/rca-reasoning)의 가설·프롬프트 입력에 맞춰져 있어 그대로 이어 쓸 수 있습니다.

```bash
python -m mso_rca --data ./data export --mode mlt --labels -o re2.jsonl   # --labels: 정답 포함(평가용)
python -m incident_retriever eval re2.jsonl --label fault -k 5             # 같은 장애 유형 사례 검색 평가
```

```python
import json
from rca_reasoning import build_prompt, generate_hypotheses

rec = json.loads(open("re2.jsonl").readline())
evidence = {svc: [(kind, z) for kind, z, *_ in evs] for svc, evs in rec["evidence"].items()}
hyps = generate_hypotheses([tuple(c) for c in rec["candidates"]], evidence)
messages, schema = build_prompt("…관측 요약…", rec["candidates"], hyps)
```

RE2 180건(Metric+Log+Trace)으로 이어 본 결과입니다.

| 연결 | 측정 | 결과 |
|---|---|---|
| → incident-retriever | 같은 장애 유형의 다른 케이스를 상위 5건 안에서 찾는 비율 (leave-one-out) | hit@5 95.0%, MRR 0.844 (무작위 59.1%) |
| → rca-reasoning | 1순위 후보가 맞은 166건에서 1순위 가설의 장애 유형이 맞은 비율 | 50.6% (지연 27/27, 디스크 25/30, CPU 22/30, 소켓 7/29, 메모리 3/28, 패킷 손실 0/22) |

메모리 누수와 패킷 손실은 RE2에서 원인 서비스의 고유 신호보다 지연·오류 증상이 먼저 커서, 신호 조합만으로 유형을 가리기 어렵습니다.

## 모듈

| 모듈 | 내용 |
|---|---|
| `mso_rca.align` | 케이스 디렉터리 읽기, 장애 기준 시각 중심 시간 구간화, 메트릭 특징 |
| `mso_rca.logtpl` | 로그 템플릿 추출(가변 값 마스킹), 신규 템플릿 탐지, 로그 압축 요약 |
| `mso_rca.tracefeat` | 스팬 부모/자식 관계로 배타 시간·호출 구간 지연·오류율 계산, 호출 그래프 |
| `mso_rca.anomaly` | 강건 z-점수, 특징 종류별 척도 하한, 서비스·호출 구간별 집계 |
| `mso_rca.fusion` | 데이터 유형 가중 융합, 근본 원인 순위, 후처리 확장 지점 |
| `mso_rca.evaluate` | AC@k, Avg@5 |
| `mso_rca.pipeline` | 케이스별 특징 캐시와 병렬 적재 |
| `mso_rca.cli` | `check` · `run` · `compare` · `case` · `export` 명령 |

## 테스트

```bash
pip install -e ".[dev]"
pytest -q
```

테스트는 RE2 형식을 흉내 낸 합성 케이스를 만들어 쓰므로 데이터셋 없이 돌아갑니다.

## 관련 저장소

[OKESTRO-AICloudRecovery](https://github.com/OKESTRO-AICloudRecovery)의 2차년도 공개 결과물입니다.

- [trace-knowledge-graph](https://github.com/OKESTRO-AICloudRecovery/trace-knowledge-graph) — 트레이스 기반 서비스 의존 지식 그래프
- [incident-retriever](https://github.com/OKESTRO-AICloudRecovery/incident-retriever) — 유사 인시던트 하이브리드 검색
- [rca-reasoning](https://github.com/OKESTRO-AICloudRecovery/rca-reasoning) — LLM 근본원인 추론 프롬프트·가설 검증
- [lightweight-mllm](https://github.com/OKESTRO-AICloudRecovery/lightweight-mllm) — 운영 시각 데이터 VQA 데이터셋과 경량 MLLM 벤치마크

## 라이선스

[Apache License 2.0](LICENSE). 평가 데이터셋 RCAEval은 저장소에 포함하지 않으며 MIT 라이선스를 따릅니다.

## 사사

이 소프트웨어는 2025년도 정부(과학기술정보통신부)의 재원으로 정보통신기획평가원의 지원을 받아 수행된 연구의 결과물입니다.
(RS-2025-25441560, 클라우드 장애극복을 위한 AI 어시스턴트 기반 운영·관리 자동화 기술개발)

---

**English.** MSO-RCA aligns metrics, logs and distributed traces on a common time grid around the failure time, scores each feature with a robust z-score against the normal window, and fuses the per-source scores (log-compressed, weighted) into a ranked list of root-cause services with evidence. On RCAEval RE2 (180 cases) it reaches AC@1 92.2% / Avg@5 98.0% with all three sources. Training-free, deterministic, numpy/pandas only.
