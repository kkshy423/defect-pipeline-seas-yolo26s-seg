ARG PYTHON_IMAGE=python:3.10-slim-bookworm
FROM scratch AS facdet_wheels
COPY requirements/core.txt /core/
COPY requirements/yolo.txt /seas/

FROM ${PYTHON_IMAGE}

ENV PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    YOLO_AUTOINSTALL=false WANDB_MODE=disabled HOME=/tmp

ARG FACDET_DEBIAN_MIRROR=https://deb.debian.org
RUN sed -i "s|URIs: https\?://deb\.debian\.org|URIs: ${FACDET_DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources \
    && apt-get -o Acquire::Retries=2 update \
    && apt-get -o Acquire::Retries=2 install -y --no-install-recommends \
      ca-certificates git libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory /opt/fac-det/assets/seas-reuse/vendor/SeaS
ARG FACDET_CUDA_WHEELS=https://download.pytorch.org/whl/cu128
ARG FACDET_PYPI_INDEX=https://pypi.org/simple
COPY requirements/core.txt /opt/fac-det/requirements/
RUN --mount=type=cache,target=/tmp/.cache/pip \
    --mount=type=bind,from=facdet_wheels,source=/core,target=/tmp/facdet-wheels \
    python -m pip install --index-url "$FACDET_PYPI_INDEX" pip==25.3 \
    && python -m pip install --no-deps --index-url "$FACDET_CUDA_WHEELS" \
      torch==2.7.1+cu128 torchvision==0.22.1+cu128 \
    && { set -- /tmp/facdet-wheels/*.whl; \
         if [ -f "$1" ]; then python -m pip install --no-deps "$@"; fi; } \
    && python -m pip install --index-url "$FACDET_PYPI_INDEX" \
      torch==2.7.1+cu128 torchvision==0.22.1+cu128 \
      -r /opt/fac-det/requirements/core.txt \
    && python -m pip check

ARG VARIANT
COPY requirements/yolo.txt /opt/fac-det/requirements/
RUN --mount=type=cache,target=/tmp/.cache/pip \
    if [ "$VARIANT" = "seas-yolo" ]; then \
      python -m pip install --index-url "$FACDET_PYPI_INDEX" \
        -r /opt/fac-det/requirements/yolo.txt; \
    fi
COPY --chown=65532:65532 . /opt/fac-det/
RUN --mount=type=cache,target=/tmp/.cache/pip \
    --mount=type=bind,from=facdet_wheels,source=/seas,target=/tmp/facdet-wheels \
    if [ "$VARIANT" = "seas-yolo" ]; then \
      python -m venv /opt/fac-det/assets/seas-reuse/env \
      && /opt/fac-det/assets/seas-reuse/env/bin/python -m pip install \
           --index-url "$FACDET_PYPI_INDEX" pip==25.3 \
      && { set -- /tmp/facdet-wheels/*.whl; \
           if [ -f "$1" ]; then \
             /opt/fac-det/assets/seas-reuse/env/bin/python -m pip install --no-deps "$@"; \
           fi; } \
      && /opt/fac-det/assets/seas-reuse/env/bin/python -m pip install \
           --index-url "$FACDET_PYPI_INDEX" \
           -r /opt/fac-det/requirements/seas-frozen.txt \
      && /opt/fac-det/assets/seas-reuse/env/bin/python -m pip check; \
    fi
WORKDIR /workspace
USER 65532:65532
ENTRYPOINT ["python", "/opt/fac-det/runtime/entrypoint.py"]

ARG ALGORITHM_ID
ARG ALGORITHM_VERSION
LABEL com.facdet.algorithm.contract="1.0" \
      com.facdet.algorithm.id="${ALGORITHM_ID}" \
      com.facdet.algorithm.version="${ALGORITHM_VERSION}"

