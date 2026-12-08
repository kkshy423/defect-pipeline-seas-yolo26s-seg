#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo 'Usage: bash build.sh GPU_INDEX OUTPUT_DIR' >&2
    exit 2
fi
GPU_INDEX=$1
DEST=$(realpath -m "$2")
cd "$(dirname "$0")"
CONTEXT=$PWD
case "$DEST/" in
    "$CONTEXT/"*) echo 'Put build outputs outside the Docker build context' >&2; exit 2 ;;
esac
mkdir -p "$DEST"
python3 -c 'import json; print(json.load(open("algorithm.json"))["image"]["reference"])' > "$DEST/image-reference.txt"
IMAGE=$(cat "$DEST/image-reference.txt")
ID=$(python3 -c 'import json; print(json.load(open("algorithm.json"))["algorithm"]["id"])')
VERSION=$(python3 -c 'import json; print(json.load(open("algorithm.json"))["algorithm"]["version"])')
VARIANT=$(python3 -c 'import json; print(json.load(open("adapter.json"))["variant"])')
WHEEL_CONTEXT=()
if [ -n "${FACDET_WHEELHOUSE:-}" ]; then
    WHEEL_CONTEXT+=(--build-context "facdet_wheels=$FACDET_WHEELHOUSE")
fi
docker version >/dev/null
docker build --platform linux/amd64 --network "${FACDET_BUILD_NETWORK:-default}" \
  --build-arg VARIANT="$VARIANT" \
  --build-arg ALGORITHM_ID="$ID" --build-arg ALGORITHM_VERSION="$VERSION" \
  --build-arg FACDET_DEBIAN_MIRROR --build-arg FACDET_CUDA_WHEELS --build-arg FACDET_PYPI_INDEX \
  "${WHEEL_CONTEXT[@]}" \
  -t "$IMAGE" "$CONTEXT"
CONFORMANCE_USER="$(id -u):$(id -g)"
if [ "$(id -u)" -eq 0 ]; then CONFORMANCE_USER=65532:65532; fi
python3 tools/fd_algo_conformance.py --image "$IMAGE" --manifest algorithm.json \
  --gpu "$GPU_INDEX" --shm-size "$(python3 -c 'import json; print(json.load(open("algorithm.json"))["resources"]["shm_size"])')" \
  --user "$CONFORMANCE_USER" --report "$DEST/conformance-report.json"
docker image inspect --format '{{.Id}}' "$IMAGE" > "$DEST/image-id.txt"
docker image save -o "$DEST/$ID-$VERSION.tar" "$IMAGE"
cp algorithm.json "$DEST/algorithm.json"
(cd "$DEST" && sha256sum "$ID-$VERSION.tar" algorithm.json conformance-report.json > SHA256SUMS)

