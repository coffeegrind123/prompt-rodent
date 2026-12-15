# The prompt-rodent Hugging Face Space (Docker SDK, CPU). publish.py copies
# this file to the Space repository's root, next to rodent/, psq_rag/,
# fetch_assets.py, requirements.txt and app.py.
#
# Models and tables are downloaded and checked (SHA-256) at build time, so a
# restart doesn't download them again.
FROM python:3.12-slim

ARG TORCH_VERSION=2.14.1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    USE_HUB_KERNELS=0 \
    TORCH_DISABLE_NATIVE_JIT=1 \
    PSQ_OPENROUTER_FALLBACK_MODEL=none \
    PSQ_STRUCT_OPENROUTER_FALLBACK_MODEL=none \
    GRADIO_ANALYTICS_ENABLED=False \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    RODENT_ASSET_DIR=/home/user/assets/space

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==$TORCH_VERSION"
COPY requirements.txt space-requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt -r /tmp/space-requirements.txt && rm /tmp/*.txt

# Spaces run the container as uid 1000.
RUN useradd --uid 1000 --create-home user
USER user
WORKDIR /home/user/app
COPY --chown=user rodent ./rodent
COPY --chown=user psq_rag ./psq_rag
COPY --chown=user fetch_assets.py app.py LICENSE NOTICE ./
RUN python fetch_assets.py --dest /home/user/assets

EXPOSE 7860
CMD ["python", "app.py"]
