# syntax=docker/dockerfile:1
# PyTorch 2.11.0 runtime with CUDA 12.8: works with the TrueNAS 25.10 driver (570)
# and includes the RTX 2080 Ti (sm_75). It already has torch, torchvision,
# torchaudio, numpy and Pillow.
FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime@sha256:eee11b3b3872a8c838e35ef48f08b2d5def2080902c7f666831310ca1a0ef2be

LABEL org.opencontainers.image.source="https://github.com/b11015006/TrueNAS-transformers" \
      org.opencontainers.image.title="TrueNAS transformers" \
      org.opencontainers.image.description="Gradio app that runs Hugging Face transformers and diffusers models from a local cache"

# transformers and diffusers are pinned exactly and together: the app reads internal
# task maps (SUPPORTED_TASKS, AutoPipeline mappings, _sanitize_parameters), and
# diffusers uses transformers for its text encoders.
COPY requirements.txt /opt/app/requirements.txt
# The constraints keep pip from replacing the base image's CUDA build of torch.
RUN python -m pip list --format=freeze | grep -E '^(torch|torchvision|torchaudio)==' > /tmp/torch.txt && \
    python -m pip install --no-cache-dir --break-system-packages \
      -c /tmp/torch.txt -r /opt/app/requirements.txt && \
    rm /tmp/torch.txt

RUN groupadd --gid 568 app && \
    useradd --system --uid 568 --gid 568 --home-dir /home/app --shell /usr/sbin/nologin app && \
    install -d -o 568 -g 568 /home/app /hf /work

COPY app/ /opt/app/
# Task lists and model-class maps of both libraries, so the running app's model
# picker needs neither library; each is imported when a model needs it.
RUN python /opt/app/build_manifest.py /opt/app/manifest.json

ENV HOME=/home/app \
    HF_HOME=/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_TEMP_DIR=/tmp/gradio \
    OMP_NUM_THREADS=4 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER 568:568
WORKDIR /opt/app
EXPOSE 7860

HEALTHCHECK --interval=20s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=3).close()"

ENTRYPOINT ["python", "/opt/app/app.py"]
