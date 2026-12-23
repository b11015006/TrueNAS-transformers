# TrueNAS transformers

A Gradio app for TrueNAS SCALE that runs Hugging Face `transformers` and `diffusers`
pipelines from a local Hub cache. Load a model, pick a task and run it, in the browser or
through the API.

- **Two libraries, one GPU.** A cached `model_index.json` means diffusers, a `config.json`
  means transformers. Both share one loaded model and one queue, so jobs never overlap.
- **The model has its own process** ([worker.py](app/worker.py)). Unloading ends it, which frees
  all its GPU memory and RAM. Running out of GPU memory also ends it, so the next run loads the
  model again.
- **Tasks and options come from the libraries**, collected into `manifest.json` during the
  image build. The app reads internal task maps, so both libraries are pinned exactly in
  [pyproject.toml](pyproject.toml): upgrade them together and run the smoke test.
- **Offline by default.** Only the Download action fetches models. `trust_remote_code` is
  always off, because a repo's own code would run with the HF token and a writable cache.
- **Results are temporary.** Past results are the files in Gradio's temp folder. Gradio
  deletes old ones, and replacing the container clears them all.

## Local pipelines

A folder `$HF_HOME/local/<name>` with a `model_index.json`, `modular_model_index.json` or
`config.json` is listed as `local:<name>`.

- Assemble one from relative symlinks into `hub/` snapshots. Keep shared parts in
  `local/_components/`: folders starting with `_` or `.` aren't listed.
- A pre-quantized component saved with `save_pretrained` loads quantized with no extra setting.
- Modular pipelines (FLUX 3) load from local folders only. Components in the folder are used
  instead of the Hub repos the index names.
- FLUX 3's prompt upsampler is left out unless the folder has a `prompt_upsampler/`. Without
  it, write full scene captions: short prompts give generic images.
- When quantizing a FLUX 3 transformer, keep `x_embedders`, `context_embedder`, the timestep
  embedders, `norm_out` and `proj_out` unquantized: diffusers reads the compute dtype from them.
- On a GPU without native bfloat16, NF4 parts run faster with
  `"bnb_4bit_compute_dtype": "float32"` in their `config.json`.

## Test locally

On Linux or WSL. The test runs on CPU with small models.

```bash
docker build -f docker/Dockerfile -t truenas-transformers:local .
# One-time test cache:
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

[tests/smoke.sh](tests/smoke.sh) drives the API only, so also open the UI after changing it:

```bash
docker run --rm -p 127.0.0.1:10001:80 -v ~/hf-test/hub:/hf/hub:ro truenas-transformers:local
```

## API

`/run` loads the model if needed and keeps it loaded for the next call. Through the portal,
which asks for a login and uses Caddy's internal CA:

```python
import base64
from gradio_client import Client, handle_file
login = base64.b64encode(b"<user>:<password>").decode()
c = Client("https://<portal>/hf/", headers={"Authorization": f"Basic {login}"},
           ssl_verify="caddy-root.crt")     # the portal's root certificate
c.view_api()     # every endpoint with its parameters and results
asr = ("automatic-speech-recognition", "<repo id>")
opts = c.predict(*asr, api_name="/task_info")[0]   # presets JSON
result = c.predict(
    *asr, "auto", "default",     # device, dtype
    None, None, None, handle_file("talk.mkv"), None,     # text, image, second image, audio, video
    0, 0, opts, api_name="/run")     # start, end (0 = to the end), options
```

On the NAS itself, the port published in [compose.yaml](docker/compose.yaml) needs no login or
certificate.

## Publish a release

Push a `vX.Y.Z` tag. The [image workflow](.github/workflows/image.yml) builds and tests the
image, then publishes it to GHCR.

## Deploy on TrueNAS

The app runs as a custom app from the published image, behind the login of
[TrueNAS-Portal](https://github.com/b11015006/TrueNAS-Portal).

1. Give UID 568 `rwx` on the `$JUPITER/huggingface` dataset (HF_HOME: hub cache and token),
   with recursive ACL entries plus defaults so new downloads inherit them, and read access to
   `token`.
2. Confirm NVIDIA support is enabled and the GPU appears under Apps. Nothing coordinates VRAM
   with other apps such as ComfyUI, so unload a large model before a big render there.
3. Render the host paths, from WSL at the repository root:

   ```bash
   export JUPITER=/mnt/<pool>/Jupiter
   docker compose -f docker/compose.yaml config --no-normalize
   ```

4. In Apps → Discover Apps → Install via YAML, name the app `transformers` and paste the
   `services` section of the output. If the dataset moves to another pool, render again and
   update the app.
5. Add the app to the portal: in TrueNAS-Portal's Caddyfile, `redir /hf /hf/` and a
   `handle_path /hf/*` block that proxies to the port published in `compose.yaml`, plus a link
   in `site/index.html`. Upload both files and redeploy `portal`.
