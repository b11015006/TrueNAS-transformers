#!/usr/bin/env bash
# Smoke test on CPU: start the image with a read-only HF cache and drive its API.
# Usage: bash tests/smoke.sh [image] [hf cache dir]
# The cache must hold openai/whisper-tiny, microsoft/resnet-18, hf-internal-testing/tiny-sd-pipe,
# distilbert/distilbert-base-uncased-finetuned-sst-2-english and the dataset
# hf-internal-testing/librispeech_asr_dummy (see README).
set -euo pipefail

IMAGE=${1:-truenas-transformers:local}
HF=${2:-$HOME/hf-test}
HERE=$(cd "$(dirname "$0")" && pwd)
NAME=transformers-smoke-$$
WORK=$(mktemp -d)
chmod 777 "$WORK"
trap 'docker rm -f "$NAME" >/dev/null 2>&1 || true; rm -rf "$WORK"' EXIT

echo "== image has no ffmpeg"
if docker run --rm --entrypoint sh "$IMAGE" -c 'command -v ffmpeg'; then
  echo "unexpected ffmpeg in image"; exit 1
fi

echo "== speech fixture"
PARQUET=$(ls "$HF"/hub/datasets--hf-internal-testing--librispeech_asr_dummy/snapshots/*/clean/validation-*.parquet | head -1)
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e UV_CACHE_DIR=/tmp/uv -v "$PARQUET:/in.parquet:ro" -v "$WORK:/out" -v "$HERE:/tests:ro" \
  ghcr.io/astral-sh/uv:0.9.30-python3.12-bookworm-slim \
  uv run --quiet --with pyarrow --with av==19.1.0 --with numpy python /tests/make_fixture.py /in.parquet /out
chmod a+r "$WORK"/*

echo "== reference SRT from transcribe.py (breeze-asr-caption)"
docker run --rm --entrypoint python -v "$HF/hub:/hf/hub:ro" -v "$WORK:/media" -v "$HERE:/tests:ro" \
  "$IMAGE" /tests/reference/transcribe.py /media/speech.wav /media/ref.srt \
  --language en --model openai/whisper-tiny >/dev/null 2>&1
test -s "$WORK/ref.srt" || { echo "reference transcribe.py failed"; exit 1; }

echo "== start app (offline, read-only cache, cap_drop ALL)"
docker run -d --name "$NAME" --cap-drop ALL --security-opt no-new-privileges:true \
  -v "$HF/hub:/hf/hub:ro" -v "$WORK:/media" -v "$HERE:/tests:ro" "$IMAGE" >/dev/null
for _ in $(seq 60); do
  state=$(docker inspect -f '{{.State.Health.Status}}' "$NAME")
  [ "$state" = healthy ] && break
  [ "$(docker inspect -f '{{.State.Running}}' "$NAME")" = true ] || { docker logs "$NAME"; exit 1; }
  sleep 2
done
[ "$state" = healthy ] || { docker logs "$NAME" | tail -40; echo "not healthy"; exit 1; }

echo "== API checks"
if ! docker exec "$NAME" python /tests/client.py http://127.0.0.1:7860 /media; then
  docker logs "$NAME" 2>&1 | tail -40
  exit 1
fi
echo "smoke test passed"
