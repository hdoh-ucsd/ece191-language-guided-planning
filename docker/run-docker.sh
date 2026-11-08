#!/usr/bin/env bash
# Build and start the project's containers. Knows nothing about this project's code.
#
#   ./docker/run-docker.sh setup              # docker/.env from .env.example if missing; data/ and outputs/ folders
#   ./docker/run-docker.sh build SERVICE      # one image: gpu (CUDA + PyTorch check), mtr (Valeo4Cast MTR, 30 GB),
#                                             # nuplan-convert (nuplan-devkit, CPU)
#   ./docker/run-docker.sh run SERVICE [...]  # docker compose run --rm SERVICE ... (-e VAR=value before the service)
#   ./docker/run-docker.sh shell [SERVICE]    # bash in the mtr container (or SERVICE's)
#   ./docker/run-docker.sh status             # images, services, GPU, sizes of data/ and outputs/
#
# Config lives beside this file: compose.yaml (services, mounts) and .env (host paths of the mounts).
# The build context is the repository root, so the Dockerfiles copy from src/.
set -euo pipefail

DOCKER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${DOCKER_DIR}/.." && pwd)"
COMPOSE="docker compose -f ${DOCKER_DIR}/compose.yaml"

prepare_host() {
  if [[ ! -f "${DOCKER_DIR}/.env" ]]; then
    cp "${DOCKER_DIR}/.env.example" "${DOCKER_DIR}/.env"
    echo "setup: wrote ${DOCKER_DIR}/.env (edit it to put the data elsewhere)"
  fi
  local d
  for d in "${REPO_ROOT}"/data/{weights,nuplan,scenarionet} "${REPO_ROOT}/outputs"; do
    [[ -d "$d" ]] || { mkdir -p "$d"; echo "setup: created ${d}"; }
  done
}

usage() { awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "${BASH_SOURCE[0]}"; }

cmd="${1:-help}"; shift || true

case "$cmd" in
  setup)  prepare_host; echo "setup: done" ;;
  build)
    [[ $# -ge 1 ]] || { echo "usage: $0 build SERVICE   (gpu | mtr | nuplan-convert)" >&2; exit 2; }
    prepare_host >/dev/null; exec $COMPOSE build "$@" ;;
  run)
    [[ $# -ge 1 ]] || { echo "usage: $0 run [-e VAR=value ...] SERVICE [command ...]" >&2; exit 2; }
    prepare_host >/dev/null; exec $COMPOSE run --rm "$@" ;;
  shell)  prepare_host >/dev/null; exec $COMPOSE run --rm "${1:-mtr}" bash ;;
  status)
    local_images=(local/valeo-mtr-gpu:cu128 local/valeo-mtr:cu128 local/nuplan-convert:py39)
    for image in "${local_images[@]}"; do
      if docker image inspect "$image" >/dev/null 2>&1; then
        echo "image    : ${image} ($(docker images "$image" --format '{{.Size}}'))"
      else
        echo "image    : ${image} MISSING -- ./docker/run-docker.sh build <service>"
      fi
    done
    echo "services : $($COMPOSE config --services 2>/dev/null | tr '\n' ' ')"
    printf "gpu      : "
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo "nvidia-smi unavailable on the host"
    for d in data/weights data/nuplan data/scenarionet outputs; do
      [[ -d "${REPO_ROOT}/$d" ]] && echo "$(printf '%-9s' "$d"): $(du -sh "${REPO_ROOT}/$d" 2>/dev/null | cut -f1)" || echo "$(printf '%-9s' "$d"): absent"
    done ;;
  -h|--help|help) usage ;;
  *) echo "unknown command: $cmd" >&2; usage >&2; exit 2 ;;
esac
