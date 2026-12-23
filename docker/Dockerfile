# syntax=docker/dockerfile:1
# Build from the repository root: docker build -f docker/Dockerfile .
#
# PyTorch 2.11.0 runtime with CUDA 12.8: works with the TrueNAS 25.10 driver (570)
# and includes the RTX 2080 Ti (sm_75). It already has torch, torchvision,
# torchaudio, numpy and Pillow.
FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime@sha256:eee11b3b3872a8c838e35ef48f08b2d5def2080902c7f666831310ca1a0ef2be

LABEL org.opencontainers.image.source="https://github.com/b11015006/TrueNAS-transformers" \
      org.opencontainers.image.title="TrueNAS transformers" \
      org.opencontainers.image.description="Gradio app that runs Hugging Face transformers and diffusers models from a local cache"

# Build: the dependencies first, from pyproject.toml alone, so that a change to the code
# reuses them from the build cache.
COPY pyproject.toml /tmp/pyproject.toml
RUN python -c "import tomllib; print(*tomllib.load(open('/tmp/pyproject.toml', 'rb'))['project']['dependencies'], sep='\n')" > /tmp/requirements.txt && \
    python -m pip install --no-cache-dir --break-system-packages -r /tmp/requirements.txt && \
    rm /tmp/pyproject.toml /tmp/requirements.txt

# The package, then its manifest.json: task lists and model-class maps of both libraries, so
# the running app's model picker needs neither library; each is imported when a model needs it.
RUN --mount=type=bind,target=/src \
    python -m pip install --no-cache-dir --break-system-packages --no-deps /src && \
    python -m app.build_manifest

# Runtime: the user, settings and start command. ENV stays below the build steps, so that
# they do not write root-owned files to HOME or HF_HOME.
RUN groupadd --gid 568 app && \
    useradd --system --uid 568 --gid 568 --home-dir /home/app --shell /usr/sbin/nologin app && \
    install -d -o 568 -g 568 /home/app /hf /work

ENV HOME=/home/app \
    HF_HOME=/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=80 \
    GRADIO_TEMP_DIR=/tmp/gradio \
    OMP_NUM_THREADS=4 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER 568:568
WORKDIR /home/app
EXPOSE 80

HEALTHCHECK --interval=20s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1/', timeout=3).close()"

ENTRYPOINT ["python", "-m", "app"]
