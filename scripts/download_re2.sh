#!/usr/bin/env bash
# RCAEval RE2 공개 벤치마크(메트릭·로그·트레이스 3종 제공) 내려받기
#   출처: RCAEval (WWW 2025), https://huggingface.co/datasets/phamquiluan/RCAEval
#   원본: Zenodo DOI 10.5281/zenodo.14590730 (MIT License)
#
# 사용법: scripts/download_re2.sh [re2ob|re2tt|all] [데이터 디렉터리, 기본 ./data]
#   RE2-OB(Online Boutique) 90건 + RE2-TT(Train Ticket) 90건, 약 2.9 GB
#   원본에 없는 파일(예: re2tt_ts-auth-service_cpu_1 의 로그)은 건너뛴다.
set -euo pipefail

BASE_URL="https://huggingface.co/datasets/phamquiluan/RCAEval/resolve/main"
DATA_DIR="${2:-./data}"
PARALLEL="${PARALLEL:-8}"

case "${1:-all}" in
  re2ob) prefixes="re2ob" ;;
  re2tt) prefixes="re2tt" ;;
  all)   prefixes="re2ob re2tt" ;;
  *) echo "사용법: $0 [re2ob|re2tt|all] [데이터 디렉터리]"; exit 1 ;;
esac

list=$(mktemp)
trap 'rm -f "$list"' EXIT
for p in $prefixes; do
  if [ "$p" = "re2ob" ]; then
    services="checkoutservice currencyservice emailservice productcatalogservice recommendationservice"
  else
    services="ts-auth-service ts-order-service ts-route-service ts-train-service ts-travel-service"
  fi
  for svc in $services; do for fault in cpu mem disk delay loss socket; do for rep in 1 2 3; do
    c="${p}_${svc}_${fault}_${rep}"
    mkdir -p "$DATA_DIR/$c"
    for file in inject_time.txt metrics.parquet logs.parquet traces.parquet; do
      [ -s "$DATA_DIR/$c/$file" ] || echo "$c/$file" >> "$list"
    done
  done; done; done
done

echo "[download] 대상: $prefixes / 받을 파일 수: $(wc -l < "$list" | tr -d ' ')"
BASE_URL="$BASE_URL" DATA_DIR="$DATA_DIR" xargs -n 1 -P "$PARALLEL" sh -c \
  'curl -sSfL --retry 5 --retry-delay 3 -o "$DATA_DIR/$1.part" "$BASE_URL/$1" 2>/dev/null \
     && mv "$DATA_DIR/$1.part" "$DATA_DIR/$1" \
     || { rm -f "$DATA_DIR/$1.part"; echo "[download] 원본에 없음(건너뜀): $1"; }' _ < "$list"
echo "[download] 완료: 트레이스 포함 케이스 $(find "$DATA_DIR" -name traces.parquet | wc -l | tr -d ' ')건 ($(du -sh "$DATA_DIR" | cut -f1))"
