#!/usr/bin/env bash
# concordance: free memory before a long run, and hand it back afterwards.
#
# The T001 task text named rs2-* and n8n as the idle containers to stop. Neither
# exists on this host; only uninstantiated images are present. What actually
# competes for the six cores and the exhausted swap is proofbench-kafka, a JVM
# holding ~1.3 GB and idle for weeks.
#
# The releaseplane-* stack is deliberately left running. It serves a live demo.
#
# Usage:  ./scripts/free_memory.sh stop
#         ./scripts/free_memory.sh start

set -euo pipefail

TARGETS=(proofbench-kafka)
ACTION="${1:-}"

case "${ACTION}" in
  stop|start) ;;
  *) echo "usage: $0 {stop|start}" >&2; exit 2 ;;
esac

echo "==> memory before"
free -h | awk 'NR<=3{print "    "$0}'

for c in "${TARGETS[@]}"; do
  if ! docker inspect "${c}" >/dev/null 2>&1; then
    echo "==> ${c} does not exist, skipping"
    continue
  fi
  state="$(docker inspect -f '{{.State.Status}}' "${c}")"
  if [[ "${ACTION}" == "stop" && "${state}" == "running" ]]; then
    echo "==> stopping ${c}"
    docker stop "${c}" >/dev/null
  elif [[ "${ACTION}" == "start" && "${state}" != "running" ]]; then
    echo "==> starting ${c}"
    docker start "${c}" >/dev/null
  else
    echo "==> ${c} already ${state}, nothing to do"
  fi
done

echo "==> memory after"
free -h | awk 'NR<=3{print "    "$0}'
