"""diffusers adapter: the repo's pipeline class, or its family's class for another task.

A repo's model_index.json names its pipeline class (e.g. StableDiffusionPipeline). For
another task of the same family (image-to-image, inpainting...) the class comes from
diffusers' AutoPipeline mappings, through manifest.json. Options are the class's
__call__ parameters: their defaults from the signature, types from the annotations,
descriptions from the docstring. Inputs, tensors and callbacks are left out, and a
seed field becomes the torch.Generator.

A local folder with a modular_model_index.json is a modular pipeline (FLUX 3 has no other
kind): its inputs come from its blocks, and components are loaded from the folder.
"""

import contextlib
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

from .. import fields, hub, manifest, media

OUT_DIR = Path(os.environ.get("GRADIO_TEMP_DIR", tempfile.gettempdir())) / "outputs"
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}

# __call__ parameters the form never shows: inputs (boxes), tensors, callbacks, and what
# the app sets itself.
SKIP = {
    "self", "prompt", "image", "mask_image", "video", "generator", "latents", "output_type",
    "return_dict", "callback", "callback_steps", "callback_on_step_end",
    "callback_on_step_end_tensor_inputs", "kwargs", "timesteps", "sigmas",
    "image_cond_latents", "reference_crop",
}

# Annotations naming these mean a tensor, image or callable: not a form field.
NOT_FORM = ("Tensor", "Callable", "Image", "ndarray", "Generator", "Module")


# __call__ parameters that are inputs, and the box each fills.
INPUT_BOXES = {"prompt": "text", "image": "image", "mask_image": "image2", "video": "video"}


def presets(task):
    return {}


def _input_names(cls, params, task):
    """Which of a pipeline's parameters are inputs of the task. A class that generates and edits
    takes its image only for editing."""
    tasks = manifest.candidates({"library": "diffusers", "class_name": cls.__name__})
    skip = {"image"} if task.startswith("text-to-") and "image-to-image" in tasks else set()
    return [name for name in INPUT_BOXES if name in params and name not in skip]


def input_boxes(task, repo):
    """The input boxes the chosen model's pipeline class takes for this task."""
    cls = pipeline_class(task, repo)
    params = ({p.name for p in modular_blocks(repo).inputs} if is_modular(repo)
              else inspect.signature(cls.__call__).parameters)
    return {INPUT_BOXES[name] for name in _input_names(cls, params, task)}


def is_modular(repo):
    return bool((hub.cached_info(repo) or {}).get("blocks"))


def modular_blocks(repo):
    """The blocks of a local modular pipeline. The prompt upsampler (a separate 9B model) is
    left out unless the folder has it, so the prompt is used as typed."""
    info, folder = hub.cached_info(repo), hub.local_path(repo)
    if not info or not folder:
        raise ValueError(f"{repo} is not a local modular pipeline")

    name = info["blocks"]
    blocks = getattr(diffusers, name, None)
    if blocks is None:
        raise ValueError(f"this diffusers version has no {name}")

    blocks = blocks()

    if "prompt_upsampler" in blocks.sub_blocks and \
            not os.path.isdir(os.path.join(folder, "prompt_upsampler")):
        blocks.sub_blocks.pop("prompt_upsampler")

    return blocks


@lru_cache
def pipeline_class(task, repo):
    """The pipeline class that runs `task` for a cached diffusers repo."""
    info = hub.cached_info(repo) or {}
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


SEED = "Random seed. Empty: a new seed each run, shown in the raw result."


def _modular_specs(repo):
    specs = [fields.spec("seed", "int", None, help_text=SEED)]

    for p in modular_blocks(repo).inputs:
        if not p.name or p.name in SKIP or p.kwargs_type or "embeds" in p.name:
            continue

        kind = _annotation_kind(inspect.Parameter.empty if p.type_hint is None else p.type_hint)
        if kind is None:
            continue

        default = list(p.default) if isinstance(p.default, tuple) else p.default
        choices = list(typing.get_args(p.type_hint)) if kind == "choice" else []

        specs.append(fields.spec(p.name, kind, default, None,
                                 " ".join((p.description or "").split()),
                                 "", False, choices))

    return specs


@lru_cache
def _specs(task, repo):
    if is_modular(repo):
        return _modular_specs(repo)

    cls = pipeline_class(task, repo)
    docs = fields.parse_args_doc(inspect.getdoc(cls.__call__))
    specs = [fields.spec("seed", "int", None, help_text=SEED)]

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


def option_specs(task, repo=None):
    """__call__ options of the pipeline class; none until a model is chosen."""
    return _specs(task, repo) if repo else []


def dict_schema(option, repo, value):
    return None  # dict options (cross_attention_kwargs...) are key/value tables


def _load_modular(repo, device, dtype, offload):
    """Build the pipeline and load its components from the local folder; the VAE runs in
    float32, as the FLUX 3 docs do. Model offload is the components manager's."""
    if offload not in ("none", "model"):
        raise ValueError(f"modular pipelines support model offloading only, not {offload!r}")

    offload = offload == "model" and device.startswith("cuda")
    manager = None
    if offload:
        manager = diffusers.ComponentsManager()  # pyright: ignore[reportPrivateImportUsage]

    pipe = modular_blocks(repo).init_pipeline(hub.local_path(repo),
                                                        components_manager=manager)
    pipe.load_components(dtype={"vae": torch.float32, "default": DTYPES[dtype]},
                         local_files_only=True)

    # load_components only warns when a component fails to load.
    missing = [n for n in pipe.pretrained_component_names if getattr(pipe, n, None) is None]
    if missing:
        raise RuntimeError(f"could not load {', '.join(missing)} (see the app log)")

    if manager is not None:
        # One component on the GPU at a time. The default strategy keeps the text encoder there
        # whenever the next model's weights fit, leaving too little memory to run it.
        manager.enable_auto_cpu_offload(device=device,
                                        offload_strategy=lambda hooks, **_: hooks)

    return pipe, offload


def load_id(task, repo):
    return pipeline_class(task, repo).__name__


def load(task, repo, device, dtype, memory=None):
    """Load the pipeline and apply the memory options of the diffusers memory guide, in its
    order: layerwise casting and channels_last on the denoiser, VAE slicing and tiling, then
    either an offload method (which places the parts itself; never .to(device) first) or
    .to(device). Offloading applies on CUDA only."""
    memory = memory or {}
    offload = memory.get("offload", "none")

    if is_modular(repo):
        pipe, placed = _load_modular(repo, device, dtype, offload)
        offload = "none"
    else:
        cls = pipeline_class(task, repo)
        # Into RAM first: 4-bit parts would otherwise all go to the GPU at once, before
        # offloading is on. Offloading and .to() need the map cleared.
        pipe = cls.from_pretrained(hub.model_ref(repo),
                                   revision=hub.resolve_revision(repo),
                                   dtype=DTYPES[dtype],
                                   device_map="cpu",
                                   local_files_only=True)
        pipe.reset_device_map()
        placed = False

    pipe.set_progress_bar_config(disable=True)

    denoiser = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
    if memory.get("layerwise_fp8") and denoiser is not None \
            and hasattr(denoiser, "enable_layerwise_casting"):
        # fp8 storage, upcast to the run dtype for compute.
        denoiser.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn,
                                          compute_dtype=DTYPES[dtype])

    if memory.get("channels_last") and getattr(pipe, "unet", None) is not None:
        pipe.unet.to(memory_format=torch.channels_last)

    vae = getattr(pipe, "vae", None)
    if memory.get("vae_slicing") and vae is not None and hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    if memory.get("vae_tiling") and vae is not None and hasattr(vae, "enable_tiling"):
        vae.enable_tiling()

    if placed:
        return pipe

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


@contextlib.contextmanager
def _bf16_attention_in_fp32():
    """On a GPU without native bfloat16 (before Ampere), PyTorch's memory-efficient attention
    takes float16 and float32 only, and bfloat16 falls back to building the whole attention
    matrix (6 GiB for a 1024x1024 FLUX 3 edit). Run just the attention in float32 there."""
    if not torch.cuda.is_available() or torch.cuda.is_bf16_supported(including_emulation=False):
        yield
        return

    functional = torch.nn.functional
    original = functional.scaled_dot_product_attention

    def attention(query, key, value, attn_mask=None, **kw):
        if query.dtype != torch.bfloat16 or query.device.type != "cuda":
            return original(query, key, value, attn_mask=attn_mask, **kw)

        if attn_mask is not None and attn_mask.is_floating_point():
            attn_mask = attn_mask.float()

        return original(query.float(), key.float(), value.float(), attn_mask=attn_mask,
                        **kw).to(query.dtype)

    functional.scaled_dot_product_attention = attention
    try:
        yield
    finally:
        functional.scaled_dot_product_attention = original


def run(pipe, task, inputs, opts):
    """Run a loaded pipeline. inputs: text, image, image2 (mask), video, start, end."""
    opts = dict(opts)
    seed = opts.pop("seed", None)
    if seed is None:
        seed = random.randrange(2**31)

    modular = isinstance(
        pipe, diffusers.ModularPipeline)  # pyright: ignore[reportPrivateImportUsage]
    params = ({p.name for p in pipe.blocks.inputs} if modular
              else inspect.signature(type(pipe).__call__).parameters)

    kwargs = {}
    for kw in _input_names(type(pipe), params, task):
        v = inputs.get(INPUT_BOXES[kw])
        if INPUT_BOXES[kw] == "video" and v:
            v = media.decode_frames(v)

        if v not in (None, ""):
            kwargs[kw] = v

    # Modular: on the CPU, the same seed gives the same image with and without offloading.
    device = "cpu" if modular else pipe.device.type

    kwargs["generator"] = torch.Generator(device=device).manual_seed(int(seed))
    if "output_type" in params and task != "text-to-audio":
        kwargs["output_type"] = "pil"

    with _bf16_attention_in_fp32():
        if modular:
            result = types.SimpleNamespace(**pipe(**kwargs, **opts, output=["images"]))
        else:
            result = pipe(**kwargs, **opts)

    out: dict = {"raw": {"pipeline": type(pipe).__name__, "seed": int(seed)}}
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
                or getattr(getattr(getattr(pipe, "vae", None), "config", None),
                           "sampling_rate", None)
                or 16000)

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out["audio"] = tempfile.mktemp(suffix=".wav", dir=OUT_DIR)
        media.write_wav(out["audio"], audios[0], rate)
        out["raw"]["audio_sampling_rate"] = rate

    return out
