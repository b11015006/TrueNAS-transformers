"""Gradio app: pick a task and a cached Hub model, then run it with transformers or diffusers.

The picker needs only huggingface_hub and manifest.json (written at image build); a
library is imported the first time a model needs it (see backends/). One model is
loaded at a time, and loading and running share one queue, so jobs never overlap on
the GPU. The app is offline: models must already be in the HF cache.
"""

import gc
import json
import mimetypes
import os
import threading
from pathlib import Path

import gradio as gr
import torch
from gradio.utils import get_upload_folder

import backends
import fields
import hub
import manifest
import media
import outputs

LOCK = threading.Lock()
STATE = {"pipe": None, "key": None, "status": "No model loaded."}
BOXES = ["text", "image", "image2", "audio", "video"]
# Input box labels; diffusers calls the text a prompt and the second image a mask.
DEFAULT_LABELS = {"text": "Text", "image": "Image", "image2": "Second image"}
BOX_LABELS = {"diffusers": {"text": "Prompt", "image2": "Mask (white = repaint)"}}


HINT = ("Pick a task to filter the cached models, or type any Hub repo id and press Enter "
        "to look it up; put it in quotes (\"org/name\") to look up exactly that id when a cached "
        "model's name starts the same. Choosing a model sets the task. Run loads the model and keeps it for "
        "later runs. dtype `default` is float16 on CUDA (bfloat16 for modular pipelines), float32 on CPU.")
NONE = ("— none —", "")


QUOTES = ("'", '"')


def quoted(repo):
    """True for a repo id typed in quotes: "org/name" or 'org/name'."""
    repo = (repo or "").strip()
    return len(repo) >= 2 and repo[0] in QUOTES and repo[-1] == repo[0]


def clean_repo(repo):
    """The repo id without surrounding spaces or quotes. Quotes make the Repo id box keep
    exactly what was typed: on Enter, Gradio's dropdown picks the first suggestion that
    contains the typed text (org/name picks a cached org/name-suffix), and no
    suggestion contains a quote."""
    repo = (repo or "").strip()
    return repo[1:-1].strip() if quoted(repo) else repo


def unquote_repo(repo):
    """Show a quoted repo id without its quotes once it is committed."""
    return gr.update(value=clean_repo(repo)) if quoted(repo) else gr.update()


def local_info(repo, revision=None):
    """hub.cached_info() for a non-empty repo id, else None."""
    repo = clean_repo(repo)
    return hub.cached_info(repo, (revision or "").strip() or None) if repo else None


def local_tasks(repo, revision=None):
    """Tasks a cached repo fits, best first; None if it isn't cached."""
    info = local_info(repo, revision)
    return None if info is None else manifest.candidates(info)


def library_of(task, repo, revision=None):
    """The library for a task and repo: the repo's own, else the first that has the task."""
    info = local_info(repo, revision)
    if info and info["library"] in manifest.LIBRARIES:
        return info["library"]
    libs = manifest.libraries_for(task) if task else []
    return libs[0] if libs else None


def form_repo(library, repo, revision=None):
    """The repo the option form is built from: a cached repo of that library, else None
    (the task's own form). A repo that isn't cached, or belongs to the other library,
    has no pipeline class or config to read options from."""
    info = local_info(repo, revision)
    return clean_repo(repo) or None if info and info["library"] == library else None


def option_specs(backend, task, repo, revision):
    """The backend's option specs; none (instead of an error) if the model has no
    pipeline for the task, e.g. a diffusers class this diffusers version doesn't know."""
    try:
        return backend.option_specs(task, repo, revision)
    except (ValueError, AttributeError, OSError):
        return []


def cached_repos(task=None):
    """Cached model repos; with a task, only those that fit it."""
    try:
        from huggingface_hub import scan_cache_dir
        repos = sorted(r.repo_id for r in scan_cache_dir().repos if r.repo_type == "model")
    except Exception:
        repos = []
    repos += hub.local_repos()  # local:<name> folders in $HF_HOME/local
    if task:
        repos = [r for r in repos if task in (local_tasks(r) or [])]
    return repos


def repo_choices(task=None):
    """Repo id suggestions: a "none" entry to clear the model, then the cached models."""
    return [NONE, *[(r, r) for r in cached_repos(task)]]


def repo_suggestions(task, repo):
    """While no model is chosen, the task filters the cached-model suggestions."""
    if (repo or "").strip():
        return gr.update()
    return gr.update(choices=repo_choices(task))


def task_view(task, repo=None, revision=None):
    """Starting options (the presets), the option fields, and which input boxes and result
    components show, for a task (and the model, which decides the library)."""
    library = library_of(task, repo, revision)
    if library and task not in manifest.tasks(library):
        # The model's library has no such task (a diffusers task with a transformers
        # model): repo_info is about to switch the task, so show the bare view meanwhile.
        library = None
    shown = manifest.output_kinds(library, task) if library else set()
    out = [gr.update(visible=k in shown, value=None) for k in outputs.KINDS]
    if not library:
        return ["{}", [], *[gr.update(visible=box != "image2") for box in BOXES], *out]
    backend = backends.get(library)
    revision = (revision or "").strip() or None
    repo = form_repo(library, repo, revision)
    used = manifest.boxes(library, task)
    if repo and hasattr(backend, "input_boxes"):
        try:
            used = backend.input_boxes(task, repo, revision)  # the model's own pipeline class
        except (ValueError, AttributeError, OSError):
            pass
    labels = BOX_LABELS.get(library, {})
    return [json.dumps(backend.presets(task), ensure_ascii=False),
            option_specs(backend, task, repo, revision),
            *[gr.update(visible=box in used, label=labels.get(box, DEFAULT_LABELS.get(box)))
              if box in DEFAULT_LABELS else gr.update(visible=box in used) for box in BOXES], *out]


def option_field(f):
    """One option: Gradio's own label (the option name) and info text (its description)."""
    kind, value = f["kind"], f["value"]
    wide = kind == "json" and isinstance(value, (dict, list)) and len(fields.display(f)) > 40
    with gr.Column(scale=2 if wide else 1, min_width=340 if wide else 240):
        # interactive is explicit: Gradio infers it from event inputs, and inside gr.render
        # it decides before the fields' change listeners exist, leaving them read-only.
        kw = {"label": f["name"], "info": f["help"] or None, "interactive": True}
        if kind == "bool" and isinstance(value, bool):
            comp = gr.Checkbox(value=value, **kw)
        elif kind == "bool":
            comp = gr.Dropdown(["", "true", "false"], value="", **kw)
        elif kind == "choice":
            comp = gr.Dropdown(["", *f["choices"]], value=value if value in f["choices"] else "", **kw)
        elif kind == "json":
            text = fields.display(f)
            lines = min(12, text.count("\n") + 1) if text else 1
            comp = gr.Textbox(text, lines=lines, max_lines=20, placeholder="JSON or text", **kw)
        else:
            placeholder = {"int": "integer", "float": "number"}.get(kind, "")
            comp = gr.Textbox(fields.display(f), placeholder=placeholder, **kw)
    return comp


def dict_option_block(backend, f, repo, revision):
    """A dict option (generate_kwargs...) as its own block: one field per known key, the
    usual ones first and the rest under "More"; a key/value table when no keys are known."""
    specs = backend.dict_schema(f["name"], repo, revision, f["value"]) if repo else None
    with gr.Accordion(f["name"], open=False):  # only "Options" starts open
        if f["help"]:
            gr.Markdown(f["help"])
        if specs:
            shown = [s for s in specs if s.get("shown")]
            rest = [s for s in specs if not s.get("shown")]
            comps = []
            if shown:
                with gr.Row(equal_height=False):
                    comps += [option_field(s) for s in shown]
            if rest:
                with gr.Accordion(f"More ({len(rest)})", open=False):
                    with gr.Row(equal_height=False):
                        comps += [option_field(s) for s in rest]
            return f["name"], shown + rest, comps
        value = f["value"] if isinstance(f["value"], dict) else {}
        rows = [[k, fields.display({"kind": "json", "value": v})] for k, v in value.items()]
        table = gr.Dataframe(rows or [["", ""]], headers=["key", "value (JSON or text)"],
                             datatype=["str", "str"], column_count=2, row_count=max(1, len(rows)),
                             type="array", interactive=True, show_label=False)
        return f["name"], f, [table]


def collect_groups(groups, values):
    """The options JSON from every block's values (see option_form)."""
    opts, i = {}, 0
    for name, specs, comps in groups:
        vals, i = values[i:i + len(comps)], i + len(comps)
        if isinstance(specs, list):
            got = fields.collect_specs(specs, vals)
            if name is None:
                opts.update(got)
            elif got:
                opts[name] = got
            continue
        got = {}  # key/value table
        for row in vals[0] or []:
            key = str(row[0] if row else "").strip()
            if key:
                parsed = fields.parse_value({"kind": "json", "name": f"{name}.{key}"},
                                            row[1] if len(row) > 1 else "")
                if parsed is not None:
                    got[key] = parsed
        if got or specs["preset"]:
            opts[name] = got
    return opts


def model_decided(repo, revision, task):
    """Show the input, run and results sections only for a cached repo with a task."""
    info = local_info(repo, revision)
    ready = bool(task and info and info["library"] in manifest.LIBRARIES)
    return gr.update(visible=ready)


def memory_view(task, repo, revision):
    """Show the memory options only for diffusers, the only library that uses them."""
    return gr.update(visible=library_of(task, repo, revision) == "diffusers")


def _describe(info):
    if info["library"] == "diffusers":
        return info.get("class_name") or "diffusers pipeline"
    return ", ".join(info.get("architectures") or []) or info.get("model_type") or ""


def repo_info(repo, revision, task=None):
    """On a committed repo id: set (and lock) the task from the model, and describe it.
    The chosen task is kept if the model fits it; otherwise it is replaced by the best
    match, with a note. Cached repos are read from model_index.json or config.json;
    others from the Hub API."""
    repo = clean_repo(repo)
    if not repo:
        return gr.update(interactive=True), HINT
    info = local_info(repo, revision)
    if info is None and hub.is_local(repo):
        return gr.update(interactive=True), (
            f"`{repo}`: no such folder in $HF_HOME/local, or it has no model_index.json, "
            "modular_model_index.json or config.json.")
    if info is not None:
        found = manifest.candidates(info)
        what = _describe(info)
        note = f"Cached, {info['library']}. `{what}`" + (
            f" fits: {', '.join(found)}." if found else ". No task matches; pick one.")
    else:
        try:
            meta = hub.remote(repo, (revision or "").strip() or None)
        except RuntimeError as e:
            return gr.update(interactive=True), f"Not cached. {e}."
        tag = meta.get("pipeline_tag")
        reason = hub.unsupported(meta)
        if reason:
            note = (f"{reason}, Hub task `{tag or 'none'}`. This app runs transformers and "
                    "diffusers models only, so it can't load this repo.")
            return gr.update(interactive=True), note
        info = hub.remote_info(meta)
        found = manifest.candidates(info, tag)
        what = _describe(info)
        parts = [f"**Not cached** (Hub metadata), {info['library']}"
                 + (f". `{what}`" if what else "") + f", Hub task `{tag or 'none'}`"]
        if info.get("auto_map") and not found:
            parts.append("uses its own code (trust_remote_code), which this app never runs")
        if found:
            parts.append(f"fits: {', '.join(found)}")
        if hub.size_note(meta):
            parts.append(hub.size_note(meta))
        if meta.get("gated"):
            parts.append("gated: downloading needs an accepted license and a token")
        note = ". ".join(parts) + ". Download it into the cache to run it."
    if not found:
        return gr.update(interactive=True), note
    if task in found:
        return gr.update(value=task, interactive=False), note
    if task:
        note = f"Task changed from `{task}` to `{found[0]}`: this model doesn't fit `{task}`. " + note
    return gr.update(value=found[0], interactive=False), note


def _unload():
    STATE.update(pipe=None, key=None, status="No model loaded.")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def unload():
    with LOCK:
        _unload()
    return STATE["status"]


# Formats the app never loads; skipped on download to save space.
DOWNLOAD_IGNORE = ["*.h5", "*.msgpack", "*.ot", "*.tflite", "*.mlmodel", "*.onnx", "*.onnx_data",
                   "onnx/*", "openvino/*", "coreml/*", "flax_model*", "tf_model*", "rust_model*"]
# Pickled weights, skipped when the repo has safetensors (the libraries prefer those).
PICKLED = ["*.bin", "*.pt", "*.pth", "*.ckpt"]


def can_download(repo, revision=None):
    """Show Download only for a repo that isn't in the cache yet and that this app can run:
    not for one already downloaded (even if it isn't a transformers or diffusers model), nor
    for one the Hub says isn't a transformers or diffusers model."""
    repo = clean_repo(repo)
    if not repo or local_info(repo, revision) is not None or hub.is_downloaded(repo):
        return gr.update(visible=False)
    try:
        meta = hub.remote(repo, (revision or "").strip() or None)
    except RuntimeError:
        return gr.update(visible=False)  # not on the Hub, private, or lookups off
    return gr.update(visible=not hub.unsupported(meta))


def _files_bar(progress, repo):
    """A tqdm class for snapshot_download's files bar that reports to Gradio's progress."""
    from tqdm.auto import tqdm

    class FilesBar(tqdm):
        def update(self, n=1):
            shown = super().update(n)
            if self.total and self.unit != "B":  # the files bar, not the byte bars
                progress(self.n / self.total, desc=f"Downloading {repo}: {self.n} of {self.total} files")
            return shown

    return FilesBar


def download(repo, revision, progress=gr.Progress()):
    """Download a repo into the HF cache (with the HF token, so accepted gated repos work).
    The app runs offline (HF_HUB_OFFLINE=1); only this call goes online, holding the model
    lock so nothing loads meanwhile."""
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub import constants as hf_constants
    repo, revision = clean_repo(repo), (revision or "").strip() or None
    if not repo:
        raise gr.Error("Enter a repo id")
    progress(0, desc=f"Downloading {repo}")
    with LOCK:
        offline = hf_constants.HF_HUB_OFFLINE
        hf_constants.HF_HUB_OFFLINE = False
        try:
            files = HfApi().list_repo_files(repo, revision=revision)
            ignore = DOWNLOAD_IGNORE + (PICKLED if any(f.endswith(".safetensors") for f in files) else [])
            # One bar (files fetched) in Gradio's progress display.
            snapshot_download(repo, revision=revision, ignore_patterns=ignore,
                              tqdm_class=_files_bar(progress, repo))
        except Exception as e:
            raise gr.Error(f"Download of {repo} failed: {type(e).__name__}: {e}")
        finally:
            hf_constants.HF_HUB_OFFLINE = offline
    return f"Downloaded `{repo}`."


def start_download():
    """Swap the Download button for the progress area while a download runs."""
    return gr.update(visible=False), gr.update(visible=True, value="")


def end_download(repo, revision):
    """After a download (or a failed one): hide the progress area, refresh the cached-model
    suggestions, and re-commit the id so repo.change sees the cached model and shows Input;
    the button comes back only if the repo still isn't cached."""
    repo = clean_repo(repo)
    cached = bool(repo) and local_info(repo, revision) is not None
    choices = gr.update(choices=repo_choices(), value=repo) if cached else gr.update()
    return choices, gr.update(visible=False), can_download(repo, revision)


def _memory(offload, vae_slicing, vae_tiling, layerwise_fp8, channels_last):
    """The diffusers memory options as a hashable part of the model key."""
    return (("offload", offload or "none"), ("vae_slicing", bool(vae_slicing)),
            ("vae_tiling", bool(vae_tiling)), ("layerwise_fp8", bool(layerwise_fp8)),
            ("channels_last", bool(channels_last)))


def _model_key(task, repo, revision, device, dtype, memory=()):
    """Normalize the picker into (library, task, repo, revision, device, dtype, memory);
    memory only counts for diffusers models (a change reloads the pipeline)."""
    repo = clean_repo(repo)
    if not repo:
        raise gr.Error("Enter a repo id")
    if task and task not in manifest.tasks():
        raise gr.Error(f"Unknown task {task!r}")
    info = local_info(repo, revision)
    if info is None:
        raise gr.Error(f"{repo} has no model_index.json or config.json in the local cache: it "
                       "isn't downloaded, or it isn't a transformers or diffusers model. The app "
                       "doesn't download weights.")
    found = manifest.candidates(info)
    if found and task not in found:
        task = found[0]  # no task, or one the model doesn't fit: use the best match
    if not task:
        raise gr.Error(f"Pick a task: no task matches {repo}'s config")
    if task not in manifest.tasks(info["library"]):
        raise gr.Error(f"{repo} is a {info['library']} model, which has no {task!r} task")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype == "default":
        # FLUX 3, the modular pipeline here, overflows in float16 (black images).
        half = "bfloat16" if info.get("blocks") else "float16"
        dtype = half if device.startswith("cuda") else "float32"
    if device == "cpu" and dtype == "float16":
        dtype = "float32"  # fp16 on CPU is slow or unsupported
    memory = memory if info["library"] == "diffusers" else ()
    return info["library"], task, repo, (revision or "").strip() or None, device, dtype, memory


def _ensure_loaded(key):
    """Return the pipeline for key, loading it (and unloading any other) if needed. Hold LOCK."""
    if STATE["key"] == key:
        return STATE["pipe"]
    library, task, repo, revision, device, dtype, memory = key
    _unload()
    try:
        # Remote code is never run: a repo's own Python would run with the HF token and a
        # writable cache.
        pipe = backends.get(library).load(task, repo, revision, device, dtype, False,
                                          memory=dict(memory))
    except Exception as e:
        _unload()
        raise gr.Error(f"Loading {repo} as {task} failed: {type(e).__name__}: {e}")
    vram = f", {torch.cuda.memory_allocated() / 2**30:.2f} GiB VRAM" if device.startswith("cuda") else ""
    STATE.update(pipe=pipe, key=key,
                 status=f"Loaded `{repo}` ({library}) as **{task}** on {device} ({dtype}{vram}).")
    return pipe


def history():
    """Everything in Gradio's temp folder, newest first: images and videos for the gallery,
    captioned <hash id>/<file name>, and the other files (audio, SRT, ...) as a list."""
    files = []
    for path in Path(get_upload_folder()).rglob("*"):
        try:
            stat = path.stat()
            # Skip empty files, and hidden ones: Gradio's copies in progress start with "."
            if path.is_file() and stat.st_size and not path.name.startswith("."):
                files.append((stat.st_mtime, path))
        except OSError:
            pass  # deleted by Gradio's cleanup meanwhile
    media_files, others = [], []
    for _, path in sorted(files, reverse=True):
        kind = mimetypes.guess_type(path.name)[0] or ""
        if kind.startswith(("image/", "video/")) and kind != "image/svg+xml":
            media_files.append((str(path), f"{path.parent.name[:12]}/{path.name}"))
        else:
            others.append(str(path))
    return media_files, gr.update(value=others or None, visible=bool(others))


def history_view():
    """history() for the sidebar: a note instead of an empty gallery."""
    media_files, others = history()
    return (gr.update(value=media_files, visible=bool(media_files)), others,
            gr.update(visible=not media_files and not others["visible"]))


def run(task, repo, revision, device, dtype, text, image, image2, audio, video, start, end,
        options_json, offload="none", vae_slicing=False, vae_tiling=False, layerwise_fp8=False,
        channels_last=False):
    """Load the picked model if it isn't the loaded one, then run it on the inputs."""
    memory = _memory(offload, vae_slicing, vae_tiling, layerwise_fp8, channels_last)
    key = _model_key(task, repo, revision, device, dtype, memory)
    library, task = key[0], key[1]
    try:
        opts = {k: v for k, v in json.loads(options_json or "{}").items() if v is not None}
    except (json.JSONDecodeError, AttributeError) as e:
        raise gr.Error(f"Options must be a JSON object: {e}")
    inputs = {"text": text, "image": image, "image2": image2, "audio": audio, "video": video,
              "start": float(start or 0), "end": float(end) if end else None}
    with LOCK:
        pipe = _ensure_loaded(key)
        try:
            out = backends.get(library).run(pipe, task, inputs, opts)
        except Exception as e:
            raise gr.Error(f"{type(e).__name__}: {e}")
        status = STATE["status"]

    images = list(out.get("images") or [])
    raw = media.to_jsonable(out["raw"], images if not out.get("images") else [])
    kinds = manifest.output_kinds(library, task)
    # Images the task's own components don't show (e.g. a depth map) go to the gallery.
    show_gallery = "images" in kinds or (bool(images) and "annotated" not in kinds)
    return (status, gr.update(value=task), raw,
            gr.update(value=images or None, visible=show_gallery), out.get("audio"),
            out.get("srt"), out.get("text"), out.get("label"), out.get("highlight"),
            out.get("annotated"))


def build():
    with gr.Blocks(title="Hugging Face models", delete_cache=(3600, 3600)) as demo:
        # Everyone who opens the app sees the same files, from any tab, also closed ones.
        with gr.Sidebar(position="right", open=False) as past:
            gr.Markdown("### Past results\nNewest first, with uploads. Deleted after an hour or two, "
                        "and by app updates.")
            past_empty = gr.Markdown("No results yet.")
            # Fills the window below the text ("auto" stops at about half of it), so an opened
            # image and its buttons stay in view.
            past_media = gr.Gallery(show_label=False, columns=1, height="calc(100vh - 150px)",
                                    object_fit="contain", interactive=False, visible=False)
            past_files = gr.File(label="Other files", file_count="multiple", interactive=False,
                                 visible=False)
            history_btn = gr.Button("History", visible=False)  # API only: the list for scripts

        gr.Markdown("# Hugging Face models")

        gr.Markdown("### Model")
        with gr.Row():
            # Task filters the cached-model suggestions; set and greyed out once a model is
            # chosen, from the tasks that model fits.
            task = gr.Dropdown(manifest.tasks(), value=None, label="Task", scale=3, min_width=220)
            # Suggestions are the cached models that fit the task; any other id is looked up
            # on the Hub when committed (Enter or leaving the box). The first entry, "none",
            # clears the model: the dropdown restores its last value when emptied by hand.
            # Clearing unlocks Task and hides the sections below.
            repo = gr.Dropdown(repo_choices(), value=None, allow_custom_value=True, label="Repo id",
                               scale=4, min_width=280)
            revision = gr.Textbox(placeholder="default", label="Revision", scale=2, min_width=120)
        # API only (for scripts): free the GPU without loading something else, and list
        # the libraries imported so far (the smoke test checks the lazy import).
        unload_btn = gr.Button("Unload", visible=False)
        libs_btn = gr.Button("Libraries", visible=False)
        libs_out = gr.JSON(visible=False)
        repo_note = gr.Markdown(HINT)
        download_btn = gr.Button("Download to cache", visible=False, size="sm")
        # Takes the button's place during a download: the only component that shows the
        # download's progress bar, so the picker and the status line stay as they are.
        download_progress = gr.Markdown(visible=False, min_height=60)
        # How the model is loaded: changing any of these reloads it on the next Run.
        with gr.Accordion("Load settings", open=False):
            with gr.Row():
                device = gr.Dropdown(["auto", "cuda", "cpu"], value="auto", label="Device", scale=1,
                                     min_width=100)
                dtype = gr.Dropdown(["default", "float16", "bfloat16", "float32"], value="default",
                                    label="dtype", scale=2, min_width=130)
            # The diffusers memory guide's single-GPU options; applied when the pipeline
            # loads, so changing one reloads it on the next Run.
            with gr.Column(visible=False) as memory_col:
                gr.Markdown("Memory (diffusers pipelines)")
                with gr.Row():
                    offload = gr.Radio(
                        ["none", "model", "sequential", "group"], value="none",
                        label="Offloading (CUDA)",
                        info="model: one component on the GPU at a time. sequential: layer "
                             "by layer, least memory, very slow. group: layers with CUDA "
                             "streams, needs about 2x the model size in RAM.")
                with gr.Row():
                    vae_slicing = gr.Checkbox(label="VAE slicing",
                                              info="Decode a batch one image at a time.")
                    vae_tiling = gr.Checkbox(label="VAE tiling",
                                             info="Decode large images in tiles; tones may "
                                                  "vary slightly between tiles.")
                    layerwise_fp8 = gr.Checkbox(label="Layerwise casting (fp8)",
                                                info="Store transformer/UNet weights in fp8, "
                                                     "compute in the dtype; may lower quality.")
                    channels_last = gr.Checkbox(label="channels_last (UNet)",
                                                info="UNet memory format; may be faster or "
                                                     "slower.")

        # Input, Options and Results appear only once a model is decided: a cached repo with a task.
        with gr.Column(visible=False) as work:
            # Input: the boxes the task uses.
            gr.Markdown("### Input")
            with gr.Group():
                with gr.Row(equal_height=False):
                    text = gr.Textbox(label="Text", lines=4, min_width=240)
                    image = gr.Image(type="pil", label="Image", min_width=240, height=260)
                    image2 = gr.Image(type="pil", label="Second image", visible=False, min_width=240, height=260)
                    with gr.Column(min_width=280) as audio_col:
                        audio = gr.File(type="filepath", label="Audio or video file (audio track is used)")
                        with gr.Row():
                            start = gr.Number(value=0, label="Start (s)", min_width=100)
                            end = gr.Number(value=0, label="End (s, 0 = to the end)", min_width=100)
                    video = gr.File(type="filepath", label="Video file", min_width=240)

            # Options: one field per option of the task, prefilled with its default.
            # The fields write into `options`, a hidden JSON of what Run sends (presets and
            # changed values); `specs` lists the fields. Both are part of the API.
            options = gr.Textbox("{}", visible=False)
            specs = gr.JSON(visible=False)

            # The form depends on the model as well (its generation defaults), so it is
            # rebuilt when the task or repo changes, or a revision is submitted.
            @gr.render(inputs=[task, repo, revision],
                       triggers=[task.change, repo.change, revision.submit])
            def option_form(task_name, repo_id, rev):
                library = library_of(task_name, repo_id, rev) if task_name else None
                if library is None or task_name not in manifest.tasks(library):
                    return
                backend = backends.get(library)
                rev = (rev or "").strip() or None
                repo_id = form_repo(library, repo_id, rev)
                every = option_specs(backend, task_name, repo_id, rev)
                main = [f for f in every if not fields.is_dict_option(f)]
                # groups: (option name or None for the top-level options, specs, components)
                groups = []
                if not every:
                    return
                with gr.Accordion("Options", open=True):
                    if main:
                        gr.Markdown("Prefilled with the defaults. Only changed values (and the "
                                    "app's presets) are sent; an empty box is unset.")
                        with gr.Row(equal_height=False):
                            groups.append((None, main, [option_field(f) for f in main]))
                    for f in (f for f in every if fields.is_dict_option(f)):
                        groups.append(dict_option_block(backend, f, repo_id, rev))

                comps = [c for _, _, cs in groups for c in cs]

                def sync(*values):
                    try:
                        return json.dumps(collect_groups(groups, values), ensure_ascii=False)
                    except ValueError as e:
                        gr.Warning(str(e))
                        return gr.update()

                for comp in comps:
                    comp.change(sync, comps, options, api_name=False)

            # Results: Run comes after all the settings, with the load status under it.
            gr.Markdown("### Results")
            run_btn = gr.Button("Run", variant="primary", size="lg")
            status = gr.Markdown(STATE["status"])
            # Shown once Run is clicked, hidden again when the task or model changes: the
            # components that suit the task (see manifest.output_kinds), then the raw result.
            with gr.Column(visible=False) as results:
                out_text = gr.Textbox(label="Text", lines=6, max_lines=30, interactive=False)
                out_label = gr.Label(label="Scores", num_top_classes=10)
                out_highlight = gr.HighlightedText(label="Entities", combine_adjacent=False)
                out_annotated = gr.AnnotatedImage(label="Boxes and masks", height=420)
                out_images = gr.Gallery(label="Images in the result", height=360)
                out_audio = gr.Audio(label="Audio", type="filepath")
                out_srt = gr.File(label="SRT")
                with gr.Accordion("Raw result", open=False):
                    out_json = gr.JSON(show_label=False)

        out_by_kind = {"text": out_text, "label": out_label, "highlight": out_highlight,
                       "annotated": out_annotated, "images": out_images, "audio": out_audio,
                       "srt": out_srt}
        view = [options, specs, text, image, image2, audio_col, video,
                *[out_by_kind[k] for k in outputs.KINDS]]
        # The view depends on the model too (its library), so a committed repo refreshes it.
        task.change(task_view, [task, repo, revision], view, api_name="task_info")
        repo.change(task_view, [task, repo, revision], view, api_name=False)
        task.change(repo_suggestions, [task, repo], repo, api_name=False)
        # repo_info may set the task, whose change event then re-checks; this also covers
        # a cached repo with no matching task, where the user picks one by hand.
        for event in (task.change, repo.change):
            event(model_decided, [repo, revision, task], work, api_name=False)
            event(memory_view, [task, repo, revision], memory_col, api_name=False)
        repo.change(repo_info, [repo, revision, task], [task, repo_note], api_name="repo_info")
        # A quoted id ("org/name") is shown without its quotes once committed.
        repo.change(unquote_repo, repo, repo, api_name=False, queue=False)
        revision.submit(repo_info, [repo, revision, task], [task, repo_note], api_name=False)
        # Refresh the cached-model suggestions on each page load.
        demo.load(lambda: gr.update(choices=repo_choices()), None, repo, api_name=False)
        # The model outlives the page, so show the current status, not the one at startup.
        demo.load(lambda: STATE["status"], None, status, api_name=False)
        repo.change(can_download, [repo, revision], download_btn, api_name=False, queue=False)
        revision.submit(can_download, [repo, revision], download_btn, api_name=False, queue=False)
        downloaded = download_btn.click(start_download, None, [download_btn, download_progress],
                                        api_name=False, queue=False) \
            .then(download, [repo, revision], download_progress, api_name="download",
                  show_progress="full", concurrency_id="model", concurrency_limit=1)
        # Both outcomes are listed because .then() doesn't run after an error.
        for event in (downloaded.success, downloaded.failure):
            event(end_download, [repo, revision], [repo, download_progress, download_btn],
                  api_name=False, queue=False, show_progress="hidden")
        unload_btn.click(unload, None, status, api_name="unload",
                         concurrency_id="model", concurrency_limit=1)
        libs_btn.click(backends.imported_libraries, None, libs_out, api_name="libraries")
        # Results show as soon as Run is clicked (the run's progress shows there), and hide
        # when the task or model changes.
        run_btn.click(lambda: gr.update(visible=True), None, results, api_name=False, queue=False)
        for event in (task.change, repo.change):
            event(lambda: gr.update(visible=False), None, results, api_name=False, queue=False)
        ran = run_btn.click(run, [task, repo, revision, device, dtype,
                            text, image, image2, audio, video, start, end, options,
                            offload, vae_slicing, vae_tiling, layerwise_fp8, channels_last],
                      [status, task, out_json, out_images, out_audio, out_srt,
                       out_text, out_label, out_highlight, out_annotated],
                      # Not on Task, which is an output only because a run may correct it.
                      show_progress_on=[status, *out_by_kind.values()],
                      api_name="run", concurrency_id="model", concurrency_limit=1)
        ran.failure(lambda: STATE["status"], None, status, api_name=False, queue=False,
                    show_progress="hidden")  # a failed run returns no status
        history_btn.click(history, None, [past_media, past_files], api_name="history", queue=False)
        for event in (demo.load, past.expand, ran.success):
            event(history_view, None, [past_media, past_files, past_empty], api_name=False,
                  queue=False, show_progress="hidden")
    return demo


if __name__ == "__main__":
    user, password = os.environ.get("APP_USERNAME"), os.environ.get("APP_PASSWORD")
    build().queue(max_size=16).launch(
        auth=(user, password) if user and password else None,
        max_file_size=os.environ.get("MAX_FILE_SIZE", "4gb"),
        show_error=True,
    )
