"""Gradio app: pick a model on disk and one of its tasks, then run it with transformers
or diffusers.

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
import traceback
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
NOTHING = {"pipe": None, "key": None, "choice": None, "status": "No model loaded."}
STATE = dict(NOTHING)

# The diffusers memory options, in the order of the form and the API.
MEMORY = ("offload", "vae_slicing", "vae_tiling", "layerwise_fp8", "channels_last")

BOXES = ["text", "image", "image2", "audio", "video"]

# Input box labels; diffusers calls the text a prompt and the second image a mask.
DEFAULT_LABELS = {"text": "Text", "image": "Image", "image2": "Second image"}
BOX_LABELS = {"diffusers": {"text": "Prompt", "image2": "Mask (white = repaint)"}}


class Choice(gr.Dropdown):
    """A dropdown whose choices change while the app runs (downloads, the chosen model). Gradio
    would refuse API values outside the first choices; the app checks them itself."""

    is_template = True  # the browser uses gr.Dropdown's code; without it the page never loads

    def preprocess(self, payload):
        return payload


def models():
    """The models on disk that fit at least one task."""
    return [r for r in hub.cached_repos() if manifest.candidates(hub.cached_info(r))]


def pick_model(repo, task=None):
    """Task offers what the model can do. The current task is kept if it fits."""
    found = manifest.candidates(hub.cached_info(repo) if repo else None)
    return gr.update(choices=found, value=task if task in found else next(iter(found), None),
                     interactive=len(found) > 1)


def library_of(task, repo):
    """The library that runs the task with this model; None until both are chosen and fit."""
    info = hub.cached_info(repo) if repo else None
    return info["library"] if task and task in manifest.candidates(info) else None


def can_load(task, repo):
    """For the current choices: the memory options (diffusers only) and whether the button works."""
    library = library_of(task, repo)
    return gr.update(visible=library == "diffusers"), gr.update(interactive=library is not None)


def show(task, repo):
    """The model block, the button, the sections below and the status, from what is loaded.
    While a model is loaded its choices are read-only; Task offers what it can switch to."""
    if not STATE["choice"]:
        return [pick_model(repo, task), gr.update(choices=models(), interactive=True),
                *[gr.update(interactive=True)] * (2 + len(MEMORY)),
                gr.update(value="Load", variant="primary",
                          interactive=library_of(task, repo) is not None),
                gr.update(visible=False), STATE["status"]]

    loaded_task, loaded_repo, *settings = STATE["choice"]
    library, load_id = STATE["key"][:2]
    tasks = [t for t in manifest.candidates(hub.cached_info(loaded_repo))
             if backends.get(library).load_id(t, loaded_repo) == load_id]

    if repo != loaded_repo or task not in tasks:
        task = loaded_task

    return [gr.update(choices=tasks, value=task, interactive=len(tasks) > 1),
            gr.update(choices=models(), value=loaded_repo, interactive=False),
            *[gr.update(value=v, interactive=False) for v in settings],
            gr.update(value="Unload", variant="secondary", interactive=True),
            gr.update(visible=True), STATE["status"]]


def vram():
    """The whole GPU's memory as a bar, other apps included: is there room to run something?"""
    if not torch.cuda.is_available():
        return "VRAM: no GPU"

    try:
        free, total = (n / 2**30 for n in torch.cuda.mem_get_info())
    except RuntimeError:  # another app fills the card: no room even to ask
        return "VRAM: full, in use by another app"

    used = total - free
    return (f"VRAM {used:.1f} of {total:.1f} GiB"
            '<div style="background: var(--border-color-primary); border-radius: 4px">'
            f'<div style="width: {100 * used / total:.0f}%; height: 6px; border-radius: 4px; '
            'background: var(--color-accent)"></div></div>')


def task_view(task, repo):
    """The options to start from (the presets), the option fields, and which input boxes and
    result components show, for a model and one of its tasks."""
    library = library_of(task, repo)
    if not library:
        return ["{}", [], *[gr.update(visible=False) for _ in (*BOXES, *outputs.KINDS)]]

    backend = backends.get(library)
    used = (backend.input_boxes(task, repo) if hasattr(backend, "input_boxes")
            else manifest.boxes(library, task))

    labels = {**DEFAULT_LABELS, **BOX_LABELS.get(library, {})}
    shown = manifest.output_kinds(library, task)

    return [json.dumps(backend.presets(task), ensure_ascii=False), backend.option_specs(task, repo),
            *[gr.update(visible=box in used, **({"label": labels[box]} if box in labels else {}))
              for box in BOXES],
            *[gr.update(visible=k in shown, value=None) for k in outputs.KINDS]]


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
            comp = gr.Dropdown(["", *f["choices"]],
                               value=value if value in f["choices"] else "", **kw)
        elif kind == "json":
            text = fields.display(f)
            lines = min(12, text.count("\n") + 1) if text else 1
            comp = gr.Textbox(text, lines=lines, max_lines=20, placeholder="JSON or text", **kw)
        else:
            placeholder = {"int": "integer", "float": "number"}.get(kind, "")
            comp = gr.Textbox(fields.display(f), placeholder=placeholder, **kw)

    return comp


def dict_option_block(backend, f, repo):
    """A dict option (generate_kwargs...) as its own block: one field per known key, the
    usual ones first and the rest under "More"; a key/value table when no keys are known."""
    specs = backend.dict_schema(f["name"], repo, f["value"]) if repo else None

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


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _unload():
    STATE.update(NOTHING)
    _free()


def _explain(e):
    if isinstance(e, torch.OutOfMemoryError):
        return ("not enough GPU memory. Under Load settings, set Offloading to model and turn on "
                "VAE tiling, or try a smaller image.")

    return f"{type(e).__name__}: {e}"


def unload():
    with LOCK:
        _unload()
    return STATE["status"]


def _files_bar(progress, repo):
    """A tqdm class for snapshot_download's files bar that reports to Gradio's progress."""
    from tqdm.auto import tqdm

    class FilesBar(tqdm):
        def update(self, n=1):
            shown = super().update(n)
            if self.total and self.unit != "B":  # the files bar, not the byte bars
                progress(self.n / self.total,
                         desc=f"Downloading {repo}: {self.n} of {self.total} files")

            return shown

    return FilesBar


def about(repo, revision):
    """The line shown before a download."""
    return hub.about(repo.strip(), (revision or "").strip()) if (repo or "").strip() else ""


def download(repo, revision, progress=gr.Progress()):
    """Download a repo into the HF cache (with the HF token, so accepted gated repos work).
    The app runs offline (HF_HUB_OFFLINE=1); only this call goes online, holding the model
    lock so nothing loads meanwhile."""
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub import constants as hf_constants

    repo, revision = (repo or "").strip(), (revision or "").strip() or None
    if not repo:
        raise gr.Error("Enter a Hugging Face id")

    progress(0, desc=f"Downloading {repo}")

    with LOCK:
        offline = hf_constants.HF_HUB_OFFLINE
        hf_constants.HF_HUB_OFFLINE = False

        try:
            files = HfApi().list_repo_files(repo, revision=revision)
            # One bar (files fetched) in Gradio's progress display.
            snapshot_download(repo, revision=revision, ignore_patterns=hub.ignored(files),
                              tqdm_class=_files_bar(progress, repo))
        except Exception as e:
            raise gr.Error(f"Download of {repo} failed: {type(e).__name__}: {e}")
        finally:
            hf_constants.HF_HUB_OFFLINE = offline

    return f"Downloaded `{repo}`." + ("" if repo in models() else " This app can't run it.")


def _model_key(task, repo, device, dtype, *memory):
    """(what identifies the loaded model, the task). The task itself only counts if the backend
    loads something else for it; the memory options only count for diffusers."""
    info = hub.cached_info(repo) if repo else None
    found = manifest.candidates(info)
    if not found:
        raise gr.Error(f"{repo or 'No model'}: not a model on disk that this app can run")

    task = task or found[0]
    if task not in found:
        raise gr.Error(f"{repo} doesn't do {task!r}, only: {', '.join(found)}")

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if dtype == "default":
        # FLUX 3, the modular pipeline here, overflows in float16 (black images).
        half = "bfloat16" if info.get("blocks") else "float16"
        dtype = half if device.startswith("cuda") else "float32"

    if device == "cpu" and dtype == "float16":
        dtype = "float32"  # fp16 on CPU is slow or unsupported

    library = info["library"]
    memory = tuple(zip(MEMORY, memory)) if library == "diffusers" else ()

    return (library, backends.get(library).load_id(task, repo), repo, device, dtype, memory), task


def _ensure_loaded(*choice):
    """Load the chosen model unless it is the loaded one (any other is unloaded first), and
    return the task. Hold LOCK."""
    key, task = _model_key(*choice)
    if STATE["key"] == key:
        STATE["choice"] = (task, *choice[1:])
        return task

    library, load_id, repo, device, dtype, memory = key
    _unload()

    error = None
    try:
        # Remote code is never run: a repo's own Python would run with the HF token and a
        # writable cache.
        pipe = backends.get(library).load(task, repo, device, dtype, False, memory=dict(memory))
    except Exception as e:
        traceback.print_exc()
        error = f"Loading {repo} failed: {_explain(e)}"

    if error:  # outside except: until then the exception holds the half-loaded model
        _unload()
        raise gr.Error(error)

    STATE.update(pipe=pipe, key=key, choice=(task, *choice[1:]),
                 status=f"Loaded `{repo}` ({library}, {load_id}) on {device} ({dtype}).")

    return task


def load_or_unload(button, *choice):
    """The Load button; it reads Unload while a model is loaded."""
    with LOCK:
        if button == "Unload":
            _unload()
        else:
            _ensure_loaded(*choice)

    return STATE["status"]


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


def run(task, repo, device, dtype, text, image, image2, audio, video, start, end, options_json,
        offload="model", vae_slicing=False, vae_tiling=False, layerwise_fp8=False,
        channels_last=False):
    """Run the model on the inputs. Scripts needn't load it first: it is loaded if it isn't."""
    choice = (task, repo, device, dtype, offload, vae_slicing, vae_tiling, layerwise_fp8,
              channels_last)

    try:
        opts = {k: v for k, v in json.loads(options_json or "{}").items() if v is not None}
    except (json.JSONDecodeError, AttributeError) as e:
        raise gr.Error(f"Options must be a JSON object: {e}")

    inputs = {"text": text, "image": image, "image2": image2, "audio": audio, "video": video,
              "start": float(start or 0), "end": float(end) if end else None}

    with LOCK:
        task = _ensure_loaded(*choice)
        library = STATE["key"][0]

        error = None
        try:
            out = backends.get(library).run(STATE["pipe"], task, inputs, opts)
        except Exception as e:
            traceback.print_exc()
            error = _explain(e)

        if error:  # outside except, as in _ensure_loaded: frees what the run had allocated
            _free()
            raise gr.Error(error)

        status = STATE["status"]

    images = list(out.get("images") or [])
    raw = media.to_jsonable(out["raw"], images if not out.get("images") else [])
    kinds = manifest.output_kinds(library, task)

    # Images the task's own components don't show (e.g. a depth map) go to the gallery.
    show_gallery = "images" in kinds or (bool(images) and "annotated" not in kinds)

    return (status, raw,
            gr.update(value=images or None, visible=show_gallery), out.get("audio"),
            out.get("srt"), out.get("text"), out.get("label"), out.get("highlight"),
            out.get("annotated"))


def build():
    with gr.Blocks(title="Hugging Face models", delete_cache=(3600, 3600)) as demo:
        # Everyone who opens the app sees the same files, from any tab, also closed ones.
        with gr.Sidebar(position="right", open=False) as past:
            gr.Markdown("### Past results\n"
                        "Newest first, with uploads. Deleted after an hour or two, "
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
        vram_bar = gr.HTML(vram)  # not gr.Label: its bars are buttons

        gr.Markdown("### Model")
        with gr.Row():
            repo = Choice(models(), value=None, label="Model", scale=4, min_width=280)
            task = Choice([], value=None, label="Task", scale=3, min_width=220, interactive=False)

        # API only (for scripts): free the GPU without loading something else, and list
        # the libraries imported so far (the smoke test checks the lazy import).
        unload_btn = gr.Button("Unload", visible=False)
        libs_btn = gr.Button("Libraries", visible=False)
        libs_out = gr.JSON(visible=False)

        with gr.Accordion("Download a model", open=False):
            with gr.Row(equal_height=True):
                new_repo = gr.Textbox(label="Hugging Face id", placeholder="org/name", scale=4)
                new_revision = gr.Textbox(label="Revision", placeholder="default", scale=2)
                download_btn = gr.Button("Download", scale=1)

            new_about = gr.Markdown()
            download_note = gr.Markdown(min_height=80)  # what the progress display needs

        # How the model is loaded; read-only, like Model, until it is unloaded.
        with gr.Accordion("Load settings", open=False):
            with gr.Row():
                device = gr.Dropdown(["auto", "cuda", "cpu"], value="auto", label="Device", scale=1,
                                     min_width=100)
                dtype = gr.Dropdown(["default", "float16", "bfloat16", "float32"], value="default",
                                    label="dtype", scale=2, min_width=130)

            # The diffusers memory guide's single-GPU options; applied when the pipeline loads.
            with gr.Column(visible=False) as memory_col:
                gr.Markdown("Memory (diffusers pipelines)")
                with gr.Row():
                    offload = gr.Radio(
                        ["none", "model", "sequential", "group"], value="model",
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

        load_btn = gr.Button("Load", variant="primary", interactive=False)
        status = gr.Markdown(STATE["status"], min_height=80)  # what the progress display needs

        # Input, Options and Results appear while a model is loaded.
        with gr.Column(visible=False) as work:
            # Input: the boxes the task uses.
            gr.Markdown("### Input")
            with gr.Group():
                with gr.Row(equal_height=False):
                    text = gr.Textbox(label="Text", lines=4, min_width=240)
                    image = gr.Image(type="pil", label="Image", min_width=240, height=260)
                    image2 = gr.Image(type="pil", label="Second image", visible=False,
                                      min_width=240, height=260)

                    with gr.Column(min_width=280) as audio_col:
                        audio = gr.File(type="filepath",
                                        label="Audio or video file (audio track is used)")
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
            # rebuilt when either changes.
            @gr.render(inputs=[task, repo],
                       triggers=[task.change, repo.change])
            def option_form(task_name, repo_id):
                library = library_of(task_name, repo_id)
                if library is None:
                    return

                backend = backends.get(library)
                every = backend.option_specs(task_name, repo_id)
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
                        groups.append(dict_option_block(backend, f, repo_id))

                comps = [c for _, _, cs in groups for c in cs]

                def sync(*values):
                    try:
                        return json.dumps(collect_groups(groups, values), ensure_ascii=False)
                    except ValueError as e:
                        gr.Warning(str(e))
                        return gr.update()

                for comp in comps:
                    comp.change(sync, comps, options, api_name=False)

            gr.Markdown("### Results")
            run_btn = gr.Button("Run", variant="primary", size="lg")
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

        repo.input(pick_model, [repo, task], task, api_name="model_info")  # the user, not show()

        # Both events: a new model may keep the task, and its options and inputs still differ.
        task.change(task_view, [task, repo], view, api_name="task_info")
        repo.change(task_view, [task, repo], view, api_name=False)

        gr.on([task.change, repo.change], lambda: gr.update(visible=False), None, results,
              api_name=False, queue=False)

        choice = [task, repo, device, dtype, offload, vae_slicing, vae_tiling, layerwise_fp8,
                  channels_last]

        page = [*choice, load_btn, work, status]

        gr.on([task.change, repo.change], can_load, [task, repo], [memory_col, load_btn],
              api_name=False, queue=False, show_progress="hidden")

        demo.load(show, [task, repo], page, api_name=False)

        loading = load_btn.click(load_or_unload, [load_btn, *choice], status, api_name=False,
                                 show_progress="full", concurrency_id="model", concurrency_limit=1)

        gr.Timer(3).tick(vram, None, vram_bar, api_name=False, queue=False, show_progress="hidden")

        gr.on([new_repo.submit, new_repo.blur, new_revision.blur], about, [new_repo, new_revision],
              new_about, api_name=False, queue=False, show_progress="hidden")

        download_btn.click(download, [new_repo, new_revision], download_note, api_name="download",
                           show_progress="full", concurrency_id="model", concurrency_limit=1) \
            .success(lambda: gr.update(choices=models()), None, repo, api_name=False, queue=False)

        unload_btn.click(unload, None, status, api_name="unload",
                         concurrency_id="model", concurrency_limit=1)

        libs_btn.click(backends.imported_libraries, None, libs_out, api_name="libraries")

        # Results show as soon as Run is clicked: the run's progress shows there.
        run_btn.click(lambda: gr.update(visible=True), None, results, api_name=False, queue=False)
        ran = run_btn.click(run, [task, repo, device, dtype,
                            text, image, image2, audio, video, start, end, options,
                            offload, vae_slicing, vae_tiling, layerwise_fp8, channels_last],
                      [status, out_json, out_images, out_audio, out_srt,
                       out_text, out_label, out_highlight, out_annotated],
                      show_progress_on=list(out_by_kind.values()),
                      api_name="run", concurrency_id="model", concurrency_limit=1)

        # Both outcomes: a failed load leaves nothing loaded, and returns no status.
        for event in (loading.success, loading.failure, ran.success, ran.failure):
            event(show, [task, repo], page, api_name=False, queue=False, show_progress="hidden")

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
