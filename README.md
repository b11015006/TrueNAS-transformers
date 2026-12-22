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
  float16 size, using the HF token if one is in `HF_HOME` (needed for private repos;
  gated repos' metadata is public). Set `HUB_METADATA_URL=off` to disable it. To look
  up an id that a cached model's name starts with (Enter would pick that suggestion),
  type it in quotes: `"org/name"` or `'org/name'`.
- **Caches without `refs/`.** A cache copied without its `refs/` folders has no
  `refs/main`; the app then reads and loads the newest snapshot.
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
- **Past results** are in the sidebar on the right: every file in Gradio's temp folder
  (`/tmp/gradio`), newest first. Images and videos are labelled `<hash id>/<file name>`; audio,
  SRT and other files are a download list. Uploads are in that folder too, so they are listed.
  Nothing is stored beyond that: Gradio deletes the files after an hour or two, and replacing
  the container (an update) clears them.
- **One model at a time, loaded on Run.** Run loads the picked model if it isn't the
  loaded one, unloading the previous model, and keeps it for later runs. Runs share one
  queue, so jobs never overlap on the GPU.
- **Local pipelines.** A folder in `$HF_HOME/local/<name>` with a `model_index.json` or
  `config.json` is listed as `local:<name>` and loaded by path (a colon never appears in a Hub
  repo id). Assemble one from relative symlinks into `hub/` snapshots, and keep shared parts in
  `local/_components/` (folders starting with `_` or `.` aren't listed). A pre-quantized
  component saved with `save_pretrained` carries its own `quantization_config`, so it loads
  quantized with no extra setting; `bitsandbytes` is in the image for that.
- **Modular pipelines, local folders only.** diffusers has FLUX 3 only as a modular pipeline
  (`modular_model_index.json`). A local folder with that index and its component folders loads
  the same way; components present in the folder are used instead of the Hub repos the index
  names. The 9B prompt upsampler is left out unless the folder has a `prompt_upsampler/`, so
  write full scene captions: short prompts give generic images. Only model offloading applies.
  The default dtype is bfloat16: FLUX 3 gives black images in float16. When quantizing a
  FLUX 3 transformer, keep `x_embedders`, `context_embedder`, the timestep embedders,
  `norm_out` and `proj_out` unquantized: diffusers reads the compute dtype from them.
  New pipeline classes need their tasks in `MODULAR_TASKS` (`app/manifest.py`).
- **bfloat16 on older GPUs.** Without native bfloat16 (2080 Ti), PyTorch's memory-efficient
  attention doesn't take it, so diffusers runs do just the attention in float32. NF4 parts are
  faster there with `"bnb_4bit_compute_dtype": "float32"` in their `config.json` (FLUX 3 at
  1024x1024: 70 s instead of 97 s).
- **Memory options for diffusers pipelines** (Model → Load settings), from diffusers'
  [memory guide](https://huggingface.co/docs/diffusers/optimization/memory) for one GPU:
  offloading (`enable_model_cpu_offload`, `enable_sequential_cpu_offload` or
  `enable_group_offload` leaf-level with CUDA streams; CUDA only, instead of `.to(device)`),
  `vae.enable_slicing()`, `vae.enable_tiling()`, fp8 layerwise casting of the transformer or
  UNet, and `channels_last` for a UNet. They apply when the pipeline loads, so a change
  reloads it. Multi-GPU `device_map`, sharded checkpoints and attention backends (extra
  libraries) are left out. `/run` takes them as optional trailing arguments.
- **No ffmpeg.** Audio and video files are decoded with PyAV.
- **Whisper long-form with timestamps** (`return_timestamps: true`, no
  `chunk_length_s`) skips the pipeline's decoding and calls `generate(...,
  return_segments=True)` directly, like `breeze-asr-caption`'s `transcribe.py`.
  Its SRT matched that script byte for byte in testing. The pipeline's own
  decoding gave different words and timestamps. The result includes an SRT file;
  with an audio start time, SRT times stay absolute.
- **Download, then run offline.** `HF_HUB_OFFLINE=1`: loading never touches the network,
  and Run refuses a repo that isn't cached. For a repo id that isn't cached, **Download to
  cache** fetches it with the HF token (gated repos once their license is accepted),
  skipping formats the app never loads (ONNX, TF, Flax...) and pickled weights when
  safetensors exist. Only that call goes online, under the model lock.
  `trust_remote_code` is always off: a repo's own code would run with the HF token and a
  writable cache.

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
docker run --rm -p 127.0.0.1:10001:80 -v ~/hf-test/hub:/hf/hub:ro truenas-transformers:local
```

## API

Every action is an endpoint. `/run` loads the model when the task, repo, revision,
device or dtype differ from the loaded one, and keeps it loaded for the next call.
On the NAS the app is reached through the portal, which asks for its password and
uses Caddy's internal CA. With `gradio_client`:

```python
import base64
from gradio_client import Client, handle_file
login = base64.b64encode(b"<user>:<password>").decode()
c = Client("https://192.168.1.64:8443/hf/", headers={"Authorization": f"Basic {login}"},
           ssl_verify="caddy-root.crt")     # the portal's root certificate
opts = c.predict("automatic-speech-recognition", "", "", api_name="/task_info")[0]   # presets JSON
status, task, raw, images, audio, srt, text, label, highlight, annotated = c.predict(
    "automatic-speech-recognition", "MediaTek-Research/Breeze-ASR-25", "", "auto", "default",
    None, None, None, handle_file("talk.mkv"), None, 0, 0, opts, api_name="/run")
```

On the NAS itself, `http://127.0.0.1:10001` needs neither.

`/run` takes task (`None` to detect it), repo id, revision, device and dtype, then
text, image, second image, audio file, video file, audio start, audio end (0 = to the
end) and the options JSON. `null` options are dropped. `/repo_info` takes a repo id,
revision and task, and returns the task to use and a note. `/task_info` takes task,
repo id and revision, and returns the presets and the option fields. `/unload` frees
the GPU; `/libraries` lists the libraries imported so far.

## Publish a release

The [image workflow](.github/workflows/image.yml) builds and tests on pull requests,
main pushes, and manual runs: it downloads the small public test models and runs
`tests/smoke.sh` on CPU. Pushing a `vX.Y.Z` tag also publishes the tested image to
`ghcr.io/b11015006/truenas-transformers` under that tag, the full Git SHA and
`latest`. Compose deploys `latest`. The workflow uses GitHub's built-in token with
package write access. No NAS or Hugging Face credentials are needed in GitHub.

## Deploy on TrueNAS

Not deployed yet. Like TrueNAS-ComfyUI, the app runs as a custom app from the
published image and is reached through
[TrueNAS-Portal](https://github.com/b11015006/TrueNAS-Portal), at
`https://192.168.1.64:8443/hf/`.

Compose uses `JUPITER` with a default of `/mnt/pool1/Jupiter`. Render the
host paths before pasting into TrueNAS. For example, from WSL at the
repository root:

```bash
export JUPITER=/mnt/pool1/Jupiter
docker compose config --no-normalize
```

Use the `services` section of the output. After a verified migration, set
`JUPITER=/mnt/pool0/Jupiter`, render again and update the app.

1. Bind the `$JUPITER/huggingface` dataset (HF_HOME: hub cache and HF token) writable
   at `/hf`. The app is reachable only behind the portal's login. Give UID 568 `rwx` on
   the dataset with recursive ACL entries plus defaults (new downloads inherit them), and
   read access to `token` (`root:apps` 0640; the app never writes it).
2. Confirm NVIDIA support is enabled and the 2080 Ti appears under Apps. Compose
   requests one NVIDIA device. ComfyUI shares the GPU and nothing coordinates VRAM
   between the two apps, so unload a large model (`/unload`) before a big render.
3. In Apps → Discover Apps → Install via YAML, name the app `transformers` and
   paste the rendered services. The port is published on `127.0.0.1:10001` only.
4. Add the app to the portal: in TrueNAS-Portal's Caddyfile, `redir /hf /hf/` and a
   `handle_path /hf/* { reverse_proxy 127.0.0.1:10001 }` block above the gallery,
   plus a link in `site/index.html`. Upload both files and redeploy `portal`.
   The app gets `GRADIO_ROOT_PATH=/hf` from Compose, so its URLs fit the path.
