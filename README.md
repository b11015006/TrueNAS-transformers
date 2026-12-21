# TrueNAS transformers

A Gradio app that runs Hugging Face `transformers` pipelines and `diffusers`
pipelines from a local Hub cache, for a TrueNAS SCALE 25.10 host with an RTX 2080 Ti.
Pick a task, give a cached repo id, and run it. The same steps are available as an
API for scripts.

- **One app, a library imported on demand.** `build_manifest.py` runs during the
  image build and writes every task and model-class map of both libraries to
  `manifest.json`. The model picker reads that and the cache through
  `huggingface_hub` only. A library is imported the first time a model needs it
  (`app/backends/`). Both share one loaded model and one queue, so a diffusion
  model and a Whisper run never overlap on the GPU.
- **Which library:** a cached `model_index.json` means diffusers (checked first,
  since diffusers repos keep their parts' `config.json` in subfolders); a
  `config.json` means transformers. For a repo that isn't cached, the Hub's
  `library_name` and `config` decide. Other repos (plain PyTorch, ...) are flagged.
- **transformers tasks** come from `SUPPORTED_TASKS`; options from each pipeline's
  `__call__` docstring and `_sanitize_parameters` signature.
- **diffusers tasks** come from the AutoPipeline mappings: text-to-image,
  image-to-image, inpainting, text/image/video-to-video and text-to-audio. A repo
  fits its own pipeline's task and the other tasks of its family (an SD repo also
  does image-to-image and inpainting). Options are the pipeline's `__call__`
  parameters with their signature defaults, plus a `seed` (empty: random, and the
  seed used is in the raw result). Text is the prompt; the second image is the
  inpainting mask. Results are images, video frames or audio.
- **Pinned together:** `transformers` and `diffusers` are pinned exactly, because
  the app reads their internal task maps and diffusers uses transformers for its
  text encoders.
- **One field per option.** Each option gets its own box, typed from the docstring
  (checkbox, choice, number, text or JSON) and prefilled with its default. Only
  changed values and the app's presets (Whisper timestamps and decoding settings,
  empty `candidate_labels`) are sent; an empty box is unset.
- **Task, then repo id.** Task filters the Repo id suggestions, which are the cached
  models that fit it. Choosing a model (pick it, or type an id and press Enter) sets
  the task from the model and greys Task out. A task the model fits is kept;
  otherwise it is replaced by the best match, with a note. Clearing the repo id
  unlocks Task. For a cached repo the tasks come from its `config.json`
  architectures, matched against each task's model classes. For an id that isn't
  cached, the app asks the Hub's metadata API (one small JSON request, no weights)
  for the task tag, architectures, parameter count and gated flag, and shows the
  float16 size. Set `HUB_METADATA_URL=off` to disable it.
- **Dict options get their own block.** `generate_kwargs` lists the chosen model's
  `generate()` arguments and `GenerationConfig`'s fields, prefilled from the model's
  cached `generation_config.json`; presets and short model settings first, the rest
  under "More". Tokenizer kwargs list the tokenizer's documented arguments. Other dict
  options are a key/value table. JSON fields also take a bare word as text.
- **Results suit the task.** Classifications show scores with bars, token
  classification highlights entities in the input text, detection and segmentation
  draw boxes or masks on the input image, ASR shows the transcript and an SRT file,
  generation tasks show text, depth estimation shows images and text-to-audio plays
  audio (see `app/outputs.py`). The raw result is always under "Raw result".
- **One model at a time, loaded on Run.** Run loads the picked model if it isn't the
  loaded one, unloading the previous model, and keeps it for later runs. Runs share one
  queue, so jobs never overlap on the GPU.
- **No ffmpeg.** Audio and video files are decoded with PyAV.
- **Whisper long-form with timestamps** (`return_timestamps: true`, no
  `chunk_length_s`) skips the pipeline's decoding and calls `generate(...,
  return_segments=True)` directly, like `breeze-asr-caption`'s `transcribe.py`.
  Its SRT matched that script byte for byte in testing. The pipeline's own
  decoding gave different words and timestamps. The result includes an SRT file;
  with an audio start time, SRT times stay absolute.
- **Weights stay offline and read-only.** `HF_HUB_OFFLINE=1`; the cache is mounted
  read-only, and Run refuses a repo that isn't cached. Download models separately (see TrueNAS-ComfyUI's README for the `uv` container).
  `trust_remote_code` is off unless the repo is listed in `TRUST_REMOTE_CODE_REPOS`.

The image is PyTorch 2.11.0 with CUDA 12.8 (`sm_75` included) plus `transformers`,
`diffusers`, `accelerate`, `gradio` and `av` from [requirements.txt](requirements.txt).

Not supported yet: CPU offload for diffusion models that don't fit the 11 GB (Flux
and other large DiT models), and single-file checkpoints such as the ComfyUI Klein
weights (`from_single_file`). Everything has been tested on CPU only.

## Test locally in Ubuntu on WSL

The WSL host's TITAN Xp (`sm_61`) isn't supported by this PyTorch build, so the
local test runs on CPU with small models.

```bash
docker build -t truenas-transformers:local .
# One-time test cache (about 470 MB):
mkdir -p ~/hf-test && docker run --rm -e HF_HOME=/hf -v ~/hf-test:/hf \
  ghcr.io/astral-sh/uv:0.9.30-python3.12-bookworm-slim uv run --with huggingface_hub python -c '
from huggingface_hub import snapshot_download as d
p = ["*.json", "*.safetensors", "*.txt", "*.model", "vocab.*"]
for r in ["openai/whisper-tiny", "distilbert/distilbert-base-uncased-finetuned-sst-2-english", "microsoft/resnet-18"]:
    d(r, allow_patterns=p)
d("hf-internal-testing/tiny-sd-pipe")
d("hf-internal-testing/librispeech_asr_dummy", repo_type="dataset")'
bash tests/smoke.sh
```

The smoke test checks that the image has no ffmpeg and builds a 65 s speech
fixture (WAV and Opus in Matroska). It makes a reference SRT with
[tests/reference/transcribe.py](tests/reference/transcribe.py) (breeze-asr-caption's
script, on CPU). It then starts the app offline with a read-only cache and
`cap_drop: ALL`, and calls its API: no library imported at startup, task options,
task detection, text and image classification, long-form ASR with timestamps, the
SRT byte for byte against the reference, a time range, transformers runs without
importing diffusers, then a tiny SD pipeline for text-to-image (same seed, same
image), image-to-image and inpainting.

To try the UI locally:

```bash
docker run --rm -p 127.0.0.1:7860:7860 -v ~/hf-test/hub:/hf/hub:ro truenas-transformers:local
```

## API

Every action is an endpoint. `/run` loads the model when the task, repo, revision,
device or dtype differ from the loaded one, and keeps it loaded for the next call.
With `gradio_client`:

```python
from gradio_client import Client, handle_file
c = Client("http://192.168.1.64:7860")           # auth=(user, password) if set
opts = c.predict("automatic-speech-recognition", "", "", api_name="/task_info")[0]   # presets JSON
status, task, raw, images, audio, srt, text, label, highlight, annotated = c.predict(
    "automatic-speech-recognition", "MediaTek-Research/Breeze-ASR-25", "", "auto", "default",
    None, None, None, handle_file("talk.mkv"), None, 0, 0, opts, api_name="/run")
```

`/run` takes task (`None` to detect it), repo id, revision, device and dtype, then
text, image, second image, audio file, video file, audio start, audio end (0 = to the
end) and the options JSON. `null` options are dropped. `/repo_info` takes a repo id,
revision and task, and returns the task to use and a note. `/task_info` takes task,
repo id and revision, and returns the presets and the option fields. `/unload` frees
the GPU; `/libraries` lists the libraries imported so far.

## Deploy on TrueNAS

Not deployed yet. The plan mirrors TrueNAS-ComfyUI: publish the image to
`ghcr.io/b11015006/truenas-transformers`, render `compose.yaml` with `JUPITER`,
and install it as a custom app.

- Mount only `$JUPITER/huggingface/hub`, read-only. The dataset root holds the
  HF token. Check that UID 568 can read the hub's `snapshots/` and `blobs/`.
- The endpoint has no login unless `APP_USERNAME` and `APP_PASSWORD` are set.
  Limit access to trusted LAN clients.
- ComfyUI shares the GPU. Nothing coordinates VRAM between the two apps, so
  unload a large model before a big render.
