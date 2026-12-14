# prompt-rodent: the tagging service (rodent/server.py) and the training and
# evaluation scripts, in one image. Models and tables are not baked in: run
# fetch_assets.py into a directory or volume and mount it at /assets.
#
#   docker build -t prompt-rodent .                                   # CUDA 13.0
#   docker build -t prompt-rodent --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .
FROM python:3.12-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu130
ARG TORCH_VERSION=2.14.1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/opt/rodent \
    RODENT_ASSET_DIR=/assets/space \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    USE_HUB_KERNELS=0 \
    TORCH_DISABLE_NATIVE_JIT=1 \
    PSQ_OPENROUTER_FALLBACK_MODEL=none \
    PSQ_STRUCT_OPENROUTER_FALLBACK_MODEL=none

# USE_HUB_KERNELS=0: transformers otherwise fetches GPU kernels from the Hub
# when a model enters training mode, which fails offline.
# TORCH_DISABLE_NATIVE_JIT=1: torch otherwise swaps some ops (T5's attention
# bias) for Triton kernels, which need a C compiler this image doesn't have.

RUN pip install --no-cache-dir --index-url "$TORCH_INDEX" "torch==$TORCH_VERSION"
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

WORKDIR /opt/rodent
COPY rodent ./rodent
COPY psq_rag ./psq_rag
COPY training ./training
COPY eval ./eval
COPY fetch_assets.py LICENSE NOTICE ./

# /assets belongs to the service user, so a fresh named volume mounted there
# takes that ownership and fetch_assets.py can write into it.
RUN useradd --uid 1000 --create-home rodent && mkdir /assets && chown rodent:rodent /assets
USER rodent
EXPOSE 8790
CMD ["python", "-m", "rodent.server"]
