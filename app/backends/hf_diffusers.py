"""diffusers adapter: the repo's pipeline class, or its family's class for another task.

A repo's model_index.json names its pipeline class (e.g. StableDiffusionPipeline). For
another task of the same family (image-to-image, inpainting...) the class comes from
diffusers' AutoPipeline mappings, through manifest.json. Options are the class's
__call__ parameters: their defaults from the signature, types from the annotations,
descriptions from the docstring. Inputs, tensors and callbacks are left out, and a
seed field becomes the torch.Generator.
"""

import inspect
import os
import random
import tempfile
import types
import typing
from functools import lru_cache
from pathlib import Path

import diffusers
import torch

import fields
import hub
import manifest
import media

OUT_DIR = Path(os.environ.get("GRADIO_TEMP_DIR", tempfile.gettempdir())) / "outputs"
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}

# __call__ parameters the form never shows: inputs (boxes), tensors, callbacks, and what
# the app sets itself.
SKIP = {
    "self", "prompt", "image", "mask_image", "video", "generator", "latents", "output_type",
    "return_dict", "callback", "callback_steps", "callback_on_step_end",
    "callback_on_step_end_tensor_inputs", "kwargs", "timesteps", "sigmas",
}
# Annotations naming these mean a tensor, image or callable: not a form field.
NOT_FORM = ("Tensor", "Callable", "Image", "ndarray", "Generator", "Module")


# __call__ parameters that are inputs, and the box each fills.
INPUT_BOXES = {"prompt": "text", "image": "image", "mask_image": "image2", "video": "video"}


def presets(task):
    return {}


def input_boxes(task, repo, revision):
    """The input boxes the chosen model's pipeline class takes for this task."""
    params = inspect.signature(pipeline_class(task, repo, revision).__call__).parameters
    return {box for name, box in INPUT_BOXES.items() if name in params}


@lru_cache
def pipeline_class(task, repo, revision):
    """The pipeline class that runs `task` for a cached diffusers repo."""
    info = hub.cached_info(repo, revision) or {}
    native = info.get("class_name")
    families = manifest.data()["diffusers"]["families"]
    for by_task in families.values():
        if native in by_task.values() and task in by_task:
            return getattr(diffusers, by_task[task])
    if native and getattr(diffusers, native, None) is not None:
        return getattr(diffusers, native)
    raise ValueError(f"no diffusers pipeline for {task} from {native or repo}")


def _annotation_kind(annotation):
    """Field kind from a type annotation, or None if it isn't a form value."""
    if annotation is inspect.Parameter.empty:
        return "json"
    text = repr(annotation)
    if any(word in text for word in NOT_FORM):
        return None
    args = [a for a in typing.get_args(annotation) if a is not type(None)]
    if typing.get_origin(annotation) is typing.Literal:
        return "choice"
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        annotation = args[0] if len(args) == 1 else None  # Optional[x] -> x; wider -> JSON
    return {bool: "bool", int: "int", float: "float", str: "str"}.get(annotation, "json")


@lru_cache
def _specs(task, repo, revision):
    cls = pipeline_class(task, repo, revision)
    docs = fields.parse_args_doc(inspect.getdoc(cls.__call__))
    specs = [fields.spec("seed", "int", None, help_text=(
        "Random seed. Empty: a new seed each run, shown in the raw result."))]
    for p in list(inspect.signature(cls.__call__).parameters.values()):
        if p.name in SKIP or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) or "embeds" in p.name:
            continue
        kind = _annotation_kind(p.annotation)
        if kind is None:
            continue
        default = None if p.default is p.empty else p.default
        doc = docs.get(p.name, {"type": "", "help": ""})
        choices = list(typing.get_args(p.annotation)) if kind == "choice" else []
        if kind == "json" and doc["type"]:
            kind = fields.parse_type(doc["type"])[0]
        specs.append(fields.spec(p.name, kind, default, None, doc["help"], doc["type"],
                                 False, choices))
    return specs


def option_specs(task, repo=None, revision=None):
    """__call__ options of the pipeline class; none until a model is chosen."""
    return _specs(task, repo, revision) if repo else []


def dict_schema(option, repo, revision, value):
    return None  # dict options (cross_attention_kwargs...) are key/value tables


# Offloading choices, from the diffusers memory guide (optimization/memory).
OFFLOAD = ["none", "model", "sequential", "group"]


def load(task, repo, revision, device, dtype, trust_remote_code, memory=None):
    """Load the pipeline and apply the memory options of the diffusers memory guide, in its
    order: layerwise casting and channels_last on the denoiser, VAE slicing and tiling, then
    either an offload method (which places the parts itself; never .to(device) first) or
    .to(device). Offloading applies on CUDA only."""
    memory = memory or {}
    cls = pipeline_class(task, repo, revision)
    pipe = cls.from_pretrained(hub.model_ref(repo), revision=hub.resolve_revision(repo, revision),
                               dtype=DTYPES[dtype],
                               local_files_only=True)
    pipe.set_progress_bar_config(disable=True)
    denoiser = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
    if memory.get("layerwise_fp8") and hasattr(denoiser, "enable_layerwise_casting"):
        # fp8 storage, upcast to the run dtype for compute.
        denoiser.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn,
                                          compute_dtype=DTYPES[dtype])
    if memory.get("channels_last") and getattr(pipe, "unet", None) is not None:
        pipe.unet.to(memory_format=torch.channels_last)
    vae = getattr(pipe, "vae", None)
    if memory.get("vae_slicing") and hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    if memory.get("vae_tiling") and hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
    offload = memory.get("offload", "none")
    if offload != "none" and device.startswith("cuda"):
        if offload == "model":
            pipe.enable_model_cpu_offload()
        elif offload == "sequential":
            pipe.enable_sequential_cpu_offload()
        elif offload == "group":
            pipe.enable_group_offload(onload_device=torch.device(device),
                                      offload_device=torch.device("cpu"),
                                      offload_type="leaf_level", use_stream=True)
        return pipe
    return pipe.to(device)


def run(pipe, task, inputs, opts):
    """Run a loaded pipeline. inputs: text, image, image2 (mask), video, start, end."""
    opts = dict(opts)
    seed = opts.pop("seed", None)
    if seed is None:
        seed = random.randrange(2**31)
    params = inspect.signature(type(pipe).__call__).parameters
    kwargs = {}
    for kw, box in INPUT_BOXES.items():
        if kw not in params:
            continue
        v = inputs.get(box)
        if box == "video" and v:
            v = media.decode_frames(v)
        if v not in (None, "") and kw in params:
            kwargs[kw] = v
    device = pipe.device.type if pipe.device.type != "mps" else "cpu"
    kwargs["generator"] = torch.Generator(device=device).manual_seed(int(seed))
    if "output_type" in params and task != "text-to-audio":
        kwargs["output_type"] = "pil"
    result = pipe(**kwargs, **opts)

    out = {"raw": {"pipeline": type(pipe).__name__, "seed": int(seed)}}
    for name in ("nsfw_content_detected",):
        if getattr(result, name, None) is not None:
            out["raw"][name] = getattr(result, name)
    images = list(getattr(result, "images", None) or [])
    frames = getattr(result, "frames", None)
    if frames is not None and len(frames):
        images = list(frames[0])  # the first video of the batch, as frames
        out["raw"]["frames"] = len(images)
    if images:
        out["images"] = images
        out["raw"]["images"] = [f"{im.width}x{im.height}" for im in images if hasattr(im, "width")]
    audios = getattr(result, "audios", None)
    if audios is not None and len(audios):
        rate = (getattr(getattr(pipe, "vae", None), "sampling_rate", None)
                or getattr(getattr(getattr(pipe, "vae", None), "config", None), "sampling_rate", None)
                or 16000)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out["audio"] = tempfile.mktemp(suffix=".wav", dir=OUT_DIR)
        media.write_wav(out["audio"], audios[0], rate)
        out["raw"]["audio_sampling_rate"] = rate
    return out
