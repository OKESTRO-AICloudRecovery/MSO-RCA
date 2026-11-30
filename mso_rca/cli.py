"""MSO-RCA 명령행 도구.

  python -m mso_rca check                    데이터셋·관측 데이터 유형 확인
  python -m mso_rca run --mode ml            Metric+Log 입력으로 전체 케이스 분석
  python -m mso_rca run --mode mlt           Metric+Log+Trace 입력으로 전체 케이스 분석
  python -m mso_rca run --mode mt            임의 조합 (m·l·t 글자 또는 metric,trace 처럼 이름 목록)
  python -m mso_rca compare [--a ml --b mlt] 두 결과 비교
  python -m mso_rca case <케이스명> --mode mlt 단일 케이스 상세 근거 출력
  python -m mso_rca export --mode mlt        케이스별 후보·근거·호출 그래프 JSONL (다른 도구 입력용)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import unicodedata
from typing import Dict, List

from . import SOURCE_LABEL, __version__, mode_label, resolve_mode
from .align import BIN_SEC, SYSTEMS, WINDOW_SEC, list_cases, parse_case
from .anomaly import KIND_LABEL
from .evaluate import FAULTS, group_summary, rank_of, summarize
from .pipeline import load_all, load_case_sources
from .fusion import analyze

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAULT_LABEL = {"cpu": "CPU 과부하", "mem": "메모리 누수", "disk": "디스크 부하",
               "socket": "소켓 고갈", "delay": "네트워크 지연", "loss": "패킷 손실"}


# --------------------------------------------------------------------------- 출력 도우미
def _w(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(s))


def _pad(s, width: int, right: bool = False) -> str:
    s = str(s)
    gap = max(width - _w(s), 0)
    return " " * gap + s if right else s + " " * gap


def _table(headers: List[str], rows: List[List], widths: List[int], align: str = "") -> str:
    """align: 열별 'l'/'r' (기본: 첫 열 왼쪽, 나머지 오른쪽)."""
    align = align or "l" + "r" * (len(widths) - 1)
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    def fmt(cells):
        return "| " + " | ".join(_pad(c, w, align[i] == "r") for i, (c, w) in enumerate(zip(cells, widths))) + " |"
    out = [line, fmt(headers), line.replace("-", "=")]
    out += [fmt(r) for r in rows]
    out.append(line)
    return "\n".join(out)


def _title(text: str) -> None:
    print()
    print("=" * 78)
    print(" " + text)
    print("=" * 78)


def _ds(key: str) -> str:
    """re2ob → RE2-OB"""
    return key[:3].upper() + "-" + key[3:].upper()


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


# --------------------------------------------------------------------------- check
def cmd_check(args) -> int:
    cases = list_cases(args.data, args.dataset)
    _title(f"[데이터셋 확인] RCAEval RE2 공개 벤치마크  (MSO-RCA v{__version__})")
    if not cases:
        print(f"  데이터가 없습니다: {args.data}  → scripts/download_re2.sh 실행 필요")
        return 1
    rows = []
    totals = {"metric": 0, "log": 0, "trace": 0}
    size = 0
    for sys_key, sys_name in SYSTEMS.items():
        cs = [c for c in cases if c.system == sys_key]
        if not cs:
            continue
        have = {s: 0 for s in totals}
        for c in cs:
            for s, fn in (("metric", "metrics.parquet"), ("log", "logs.parquet"), ("trace", "traces.parquet")):
                p = os.path.join(c.path, fn)
                if os.path.exists(p):
                    have[s] += 1
                    size += os.path.getsize(p)
        for s in totals:
            totals[s] += have[s]
        faults = sorted({c.fault for c in cs}, key=FAULTS.index)
        rows.append([f"{_ds(sys_key)} ({sys_name})", len(cs), have["metric"], have["log"], have["trace"],
                     ",".join(faults)])
    print(_table(["데이터셋", "케이스", "Metric", "Log", "Trace", "장애 유형"], rows, [28, 6, 6, 6, 6, 30], "lrrrrl"))
    n_types = sum(1 for v in totals.values() if v > 0)
    print(f"\n  전체 케이스 수        : {len(cases)}건  (데이터 용량 {size / 1e9:.2f} GB)")
    print(f"  관측 데이터 유형      : " + ", ".join(f"{SOURCE_LABEL[s]}({totals[s]}건)" for s in totals if totals[s]))
    print(f"  관측 데이터 유형 수   : {n_types}종")
    print(f"  분석 구간             : 장애 주입 전 {WINDOW_SEC // 60}분(정상) / 주입 후 {WINDOW_SEC // 60}분(이상), {BIN_SEC}초 단위")
    missing = [c.name for c in cases if not os.path.exists(os.path.join(c.path, "logs.parquet"))]
    if missing:
        print(f"  참고: 원본 데이터셋에 로그가 없는 케이스 {len(missing)}건 → {', '.join(missing)}")
    return 0


# --------------------------------------------------------------------------- run
def _progress(i: int, n: int, name: str) -> None:
    if sys.stdout.isatty():
        print(f"\r  진행 [{i:3d}/{n}] {name:<44s}", end="", flush=True)
        if i == n:
            print()
    elif i % 30 == 0 or i == n:
        print(f"  진행 [{i:3d}/{n}] {name}", flush=True)


def _summary_rows(rows: List[Dict]) -> Dict:
    return {
        "overall": summarize(rows),
        "by_system": group_summary(rows, "system"),
        "by_fault": group_summary(rows, "fault"),
    }


def cmd_run(args) -> int:
    mode, sources = resolve_mode(args.mode)
    cases = list_cases(args.data, args.dataset)
    if not cases:
        print(f"데이터가 없습니다: {args.data}")
        return 1
    _title(f"[장애 원인 분석] 입력 데이터: {mode_label(mode)}  ({len(sources)}종)")
    print(f"  분석 대상   : {'RE2-OB, RE2-TT' if args.dataset == 'all' else _ds(args.dataset)} {len(cases)}건  /  병렬 작업 {args.workers}개")
    print(f"  입력 유형   : " + " + ".join(SOURCE_LABEL[s] for s in sources))
    t0 = time.time()
    # 케이스가 적재되는 대로 바로 분석한다
    results = {}

    def on_case(name, srcs):
        results[name] = analyze(srcs)

    data = load_all(cases, sources, args.cache, args.workers, _progress, on_case)
    elapsed_load = time.time() - t0

    out_dir = os.path.join(args.out, mode)
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    volume = {s: 0 for s in sources}
    for c in cases:
        srcs = data[c.name]
        res = results[c.name]
        names = [s for s, _ in res.ranking]
        r = rank_of(names, c.root_cause)
        top = names[:5] + [""] * (5 - len(names[:5]))
        rows.append({
            "case": c.name, "system": c.system, "fault": c.fault, "root_cause": c.root_cause,
            "rank": r, "top1": top[0], "top2": top[1], "top3": top[2], "top4": top[3], "top5": top[4],
            "input_types": "+".join(SOURCE_LABEL[s] for s in res.sources_used),
            "n_input_types": len(res.sources_used),
            "call_graph_edges": res.graph_edges,
        })
        for s in sources:
            st = srcs[s].stats
            volume[s] += int(st.get("columns", 0) if s == "metric" else st.get("lines", 0) if s == "log" else st.get("spans", 0))
    elapsed = time.time() - t0

    with open(os.path.join(out_dir, "cases.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = _summary_rows(rows)
    summary.update({
        "mode": mode, "mode_label": mode_label(mode), "input_types": [SOURCE_LABEL[s] for s in sources],
        "n_cases": len(rows), "elapsed_sec": round(elapsed, 1), "volume": volume, "version": __version__,
    })
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    unit = {"metric": "개 메트릭 시계열", "log": "줄 로그", "trace": "개 트레이스 스팬"}
    print(f"\n  처리 데이터 : " + ", ".join(f"{SOURCE_LABEL[s]} {volume[s]:,}{unit[s]}" for s in sources))
    print(f"  소요 시간   : {elapsed:.1f}초 (데이터 처리 {elapsed_load:.1f}초)")
    _print_summary(summary)
    print(f"\n  결과 파일   : {os.path.relpath(out_dir, os.getcwd())}/cases.csv, summary.json")
    return 0


def _print_summary(s: Dict) -> None:
    o = s["overall"]
    print(f"\n  ▶ 근본 원인 서비스 식별 정확도 ({s['mode_label']}, {o['n']}건)")
    rows = [["전체", o["n"], _pct(o["AC@1"]), _pct(o["AC@3"]), _pct(o["Avg@5"])]]
    for k, v in sorted(s["by_system"].items()):
        rows.append([_ds(k), v["n"], _pct(v["AC@1"]), _pct(v["AC@3"]), _pct(v["Avg@5"])])
    print(_table(["구분", "케이스", "AC@1", "AC@3", "Avg@5"], rows, [12, 6, 7, 7, 7]))
    rows = []
    for k in FAULTS:
        if k in s["by_fault"]:
            v = s["by_fault"][k]
            rows.append([f"{k} ({FAULT_LABEL[k]})", v["n"], _pct(v["AC@1"]), _pct(v["AC@3"]), _pct(v["Avg@5"])])
    print(_table(["장애 유형", "케이스", "AC@1", "AC@3", "Avg@5"], rows, [22, 6, 7, 7, 7]))


# --------------------------------------------------------------------------- compare
def cmd_compare(args) -> int:
    ma, mb = resolve_mode(args.a)[0], resolve_mode(args.b)[0]
    la, lb = mode_label(ma), mode_label(mb)
    w = max(10, len(la), len(lb))
    res = {}
    for mode in (ma, mb):
        p = os.path.join(args.out, mode, "summary.json")
        if not os.path.exists(p):
            print(f"결과가 없습니다: {p}  → python -m mso_rca run --mode {mode} 먼저 실행")
            return 1
        with open(p, encoding="utf-8") as f:
            res[mode] = json.load(f)
    a, b = res[ma], res[mb]
    _title(f"[결과 비교] {la}  vs  {lb}")

    def row(label, x, y, key):
        d = (y[key] - x[key]) * 100
        return [label, _pct(x[key]), _pct(y[key]), f"{d:+.1f}%p"]

    rows = [row(f"전체 {k}", a["overall"], b["overall"], k) for k in ("AC@1", "AC@3", "Avg@5")]
    print(_table(["지표", la, lb, "변화"], rows, [16, w, w, 9]))

    rows = []
    for sys_key in sorted(a["by_system"]):
        rows.append(row(f"{_ds(sys_key)} AC@1", a["by_system"][sys_key], b["by_system"][sys_key], "AC@1"))
        rows.append(row(f"{_ds(sys_key)} Avg@5", a["by_system"][sys_key], b["by_system"][sys_key], "Avg@5"))
    print(_table(["데이터셋별", la, lb, "변화"], rows, [16, w, w, 9]))

    rows = [row(f"{k} ({FAULT_LABEL[k]})", a["by_fault"][k], b["by_fault"][k], "AC@1")
            for k in FAULTS if k in a["by_fault"]]
    print(_table(["장애 유형별 AC@1", la, lb, "변화"], rows, [22, w, w, 9]))

    # 케이스 단위 변화
    def ranks(mode):
        with open(os.path.join(args.out, mode, "cases.csv"), encoding="utf-8") as f:
            return {r["case"]: int(r["rank"]) for r in csv.DictReader(f)}
    ra, rb = ranks(ma), ranks(mb)
    better = sum(1 for k in ra if rb[k] and (ra[k] == 0 or rb[k] < ra[k]))
    worse = sum(1 for k in ra if ra[k] and (rb[k] == 0 or rb[k] > ra[k]))
    print(f"\n  케이스 단위 정답 순위 변화: 개선 {better}건 / 악화 {worse}건 / 동일 {len(ra) - better - worse}건")

    n_types = len(b["input_types"])
    improved = all(b["overall"][k] >= a["overall"][k] for k in ("AC@1", "AC@3", "Avg@5")) and \
        any(b["overall"][k] > a["overall"][k] for k in ("AC@1", "AC@3", "Avg@5"))
    print("\n  ▶ 요약")
    print(f"    - 입력 관측 데이터 유형 : {', '.join(b['input_types'])}  ({n_types}종)")
    print(f"    - {la} → {lb} : AC@1 {_pct(a['overall']['AC@1'])} → {_pct(b['overall']['AC@1'])}, "
          f"Avg@5 {_pct(a['overall']['Avg@5'])} → {_pct(b['overall']['Avg@5'])}  →  "
          f"{'성능 향상 확인' if improved else '성능 향상 없음'}")
    return 0


# --------------------------------------------------------------------------- case
def cmd_case(args) -> int:
    path = os.path.join(args.data, args.name)
    if not os.path.exists(os.path.join(path, "inject_time.txt")):
        print(f"케이스가 없습니다: {path}")
        return 1
    case = parse_case(path)
    mode, sources = resolve_mode(args.mode)
    data = load_case_sources(case, sources, args.cache)
    res = analyze(data)
    names = [s for s, _ in res.ranking]
    r = rank_of(names, case.root_cause)

    _title(f"[단일 케이스 분석] {case.name}  ({mode_label(mode)})")
    print(f"  시스템 / 장애 유형 : {SYSTEMS.get(case.system, case.system)} / {case.fault} ({FAULT_LABEL.get(case.fault, '')})")
    print(f"  실제 근본 원인     : {case.root_cause}")
    print("\n  ▶ 입력 관측 데이터")
    for s in sources:
        sd = data[s]
        if not sd.available:
            print(f"    - {SOURCE_LABEL[s]:<6s}: 없음")
            continue
        st = sd.stats
        if s == "metric":
            desc = f"메트릭 시계열 {st['columns']}개, 서비스 {len(sd.services)}개"
        elif s == "log":
            desc = f"로그 {st['lines']:,}줄 (오류 키워드 {st['error_lines']:,}줄, 신규 템플릿 {st['new_template_lines']:,}줄)"
        else:
            desc = f"스팬 {st['spans']:,}개, 서비스 {len(sd.services)}개, 호출 관계 {st['edges']}개"
        print(f"    - {SOURCE_LABEL[s]:<6s}: {desc}")

    print("\n  ▶ 근본 원인 후보 순위")
    rows = []
    for i, (svc, sc) in enumerate(res.ranking[:5], 1):
        rows.append([i, svc + ("  ◀ 정답" if svc == case.root_cause else ""), f"{sc:.3f}"])
    print(_table(["순위", "서비스", "점수"], rows, [4, 40, 7], "rlr"))
    print(f"    실제 근본 원인 순위: {r if r else '후보 외'}위")

    print("\n  ▶ 1순위 서비스의 데이터 유형별 근거 (강건 z-점수 상위)")
    top = names[0]
    for s in res.sources_used:
        ev = [e for e in res.evidence.get(top, []) if e.source == s][:3]
        if s == "trace":
            ev += sorted([e for k, es in res.evidence.items() if "->" in k and top in k.split("->")
                          for e in es], key=lambda e: -e.z)[:2]
        for e in ev:
            print(f"    - [{SOURCE_LABEL[s]:<6s}] {_pad(e.name, 52)} {_pad(KIND_LABEL.get(e.kind, e.kind), 26)} z={e.z:9.2f}")

    context = {
        "case": case.name,
        "input_observability_types": [SOURCE_LABEL[s] for s in res.sources_used],
        "n_input_types": len(res.sources_used),
        "root_cause_candidates": [{"rank": i + 1, "service": s, "score": round(v, 4)} for i, (s, v) in enumerate(res.ranking[:5])],
        "evidence": {
            SOURCE_LABEL[s]: [{"feature": e.name, "type": KIND_LABEL.get(e.kind, e.kind), "z": round(e.z, 2)}
                              for e in res.evidence.get(top, []) if e.source == s][:5]
            for s in res.sources_used
        },
        "call_graph": [{"caller": a, "callee": b_, "calls": n, "z": round(res.edge_z.get(f"{a}->{b_}", 0.0), 2)}
                       for a, b_, n in sorted(res.edges, key=lambda e: -res.edge_z.get(f"{e[0]}->{e[1]}", 0.0))[:10]],
    }
    out_dir = os.path.join(args.out, "case")
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"{case.name}.{mode}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(context, f, ensure_ascii=False, indent=2)
    print(f"\n  AI 어시스턴트 입력 컨텍스트 저장: {os.path.relpath(p, os.getcwd())}")
    return 0


# --------------------------------------------------------------------------- export
def case_record(case, res, top: int = 5, per_service: int = 5, labels: bool = False) -> Dict:
    """분석 결과 한 건 → 다른 도구 입력용 레코드.

    services 는 incident-retriever 사례 모음의 형식(서비스 → 특징 종류 → 최대 z),
    candidates·evidence 는 rca-reasoning generate_hypotheses/build_prompt 의 입력 형식이다.
    """
    names = [s for s, _ in res.ranking[:top]]
    services, evidence = {}, {}
    for svc in names:
        evs = res.evidence.get(svc, [])
        kinds: Dict[str, float] = {}
        for e in evs:
            kinds[e.kind] = round(max(kinds.get(e.kind, float("-inf")), e.z), 3)
        services[svc] = kinds
        evidence[svc] = [[e.kind, round(e.z, 3), e.source, e.name] for e in evs[:per_service]]
    edges = sorted(res.edges, key=lambda e: -res.edge_z.get(f"{e[0]}->{e[1]}", 0.0))
    rec = {
        "id": case.name,
        "system": case.system,
        "input_types": [SOURCE_LABEL[s] for s in res.sources_used],
        "candidates": [[s, round(v, 4)] for s, v in res.ranking[:top]],
        "services": services,
        "evidence": evidence,
        "call_graph": [[a, b_, n, round(res.edge_z.get(f"{a}->{b_}", 0.0), 3)] for a, b_, n in edges[:20]],
        "text": f"{case.system} 근본 원인 후보: " + ", ".join(names),
    }
    if labels:   # 정답(평가용). 운영 데이터 내보내기에는 쓰지 않는다
        rec.update({"root_cause": case.root_cause, "fault": case.fault})
    return rec


def cmd_export(args) -> int:
    mode, sources = resolve_mode(args.mode)
    cases = list_cases(args.data, args.dataset)
    if not cases:
        print(f"데이터가 없습니다: {args.data}")
        return 1
    out = args.output or os.path.join(args.out, f"export_{mode}.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    recs = {}

    def on_case(name, srcs):
        recs[name] = analyze(srcs)

    load_all(cases, sources, args.cache, args.workers, _progress, on_case)
    with open(out, "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(case_record(c, recs[c.name], args.top, args.per_service, args.labels), ensure_ascii=False) + "\n")
    print(f"  내보내기 {len(cases)}건 ({mode_label(mode)}{', 정답 포함' if args.labels else ''}) → {out}")
    return 0


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="mso_rca", description="Multi-Source Observability RCA")
    p.add_argument("--data", default=os.path.join(HERE, "data"), help="데이터셋 디렉터리")
    p.add_argument("--out", default=os.path.join(HERE, "results"), help="결과 디렉터리")
    p.add_argument("--cache", default=None, help="특징 캐시 디렉터리 (기본: 사용 안 함)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("check")
    s.add_argument("--dataset", default="all", choices=["all", *SYSTEMS])
    s.set_defaults(func=cmd_check)

    s = sub.add_parser("run")
    s.add_argument("--mode", required=True, help="입력 데이터 유형 조합: ml, mlt, mt, t … 또는 metric,trace")
    s.add_argument("--dataset", default="all", choices=["all", *SYSTEMS])
    s.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("compare")
    s.add_argument("--a", default="ml", help="기준 조합 (기본 ml)")
    s.add_argument("--b", default="mlt", help="비교 조합 (기본 mlt)")
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("export", help="케이스별 후보·근거·호출 그래프를 JSONL로 (incident-retriever·rca-reasoning 입력)")
    s.add_argument("--mode", default="mlt", help="입력 데이터 유형 조합 (기본 mlt)")
    s.add_argument("--dataset", default="all", choices=["all", *SYSTEMS])
    s.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    s.add_argument("--top", type=int, default=5, help="내보낼 후보 서비스 수")
    s.add_argument("--per-service", type=int, default=5, help="서비스당 근거 수")
    s.add_argument("--labels", action="store_true", help="정답(root_cause, fault) 포함 — 평가용")
    s.add_argument("-o", "--output", help="출력 파일 (기본 <out>/export_<mode>.jsonl)")
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("case")
    s.add_argument("name")
    s.add_argument("--mode", default="mlt", help="입력 데이터 유형 조합 (기본 mlt)")
    s.set_defaults(func=cmd_case)

    args = p.parse_args(argv)
    try:
        return args.func(args)
    except ValueError as e:   # 잘못된 모드 등
        p.error(str(e))
