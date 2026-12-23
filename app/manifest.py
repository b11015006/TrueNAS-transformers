"""Tasks, input boxes and result kinds for both libraries, without importing either.

The task lists and class maps come from manifest.json, which build_manifest.py writes
during the image build from the installed transformers and diffusers. The small tables
below say which input boxes and result components a task uses.
"""

import json
from functools import lru_cache
from pathlib import Path

LIBRARIES = ("transformers", "diffusers")

# transformers: which input boxes a task uses. A bare name is passed positionally;
# "kw=box" passes that box as keyword kw. Boxes: text, image, image2, audio, video.
# Tasks missing here use their SUPPORTED_TASKS "type".
TRANSFORMERS_INPUTS = {
    "automatic-speech-recognition": ["audio"],
    "audio-classification": ["audio"],
    "zero-shot-audio-classification": ["audio"],
    "table-question-answering": ["query=text"],
    "document-question-answering": ["image=image", "question=text"],
    "keypoint-matching": ["image", "image2"],
    "image-text-to-text": ["images=image", "text=text"],
    "any-to-any": ["text=text", "images=image", "audio=audio", "videos=video"],
}

BY_TYPE = {"text": ["text"], "image": ["image"], "audio": ["audio"], "video": ["video"],
           "multimodal": ["image"]}

# Result components per task (see outputs.py). Tasks with no entry show the raw result.
TRANSFORMERS_OUTPUTS = {
    "automatic-speech-recognition": {"text", "srt"},
    "audio-classification": {"label"},
    "zero-shot-audio-classification": {"label"},
    "text-classification": {"label"},
    "zero-shot-classification": {"label"},
    "image-classification": {"label"},
    "zero-shot-image-classification": {"label"},
    "video-classification": {"label"},
    "fill-mask": {"label"},
    "document-question-answering": {"label"},
    "token-classification": {"highlight"},
    "object-detection": {"annotated"},
    "zero-shot-object-detection": {"annotated"},
    "image-segmentation": {"annotated"},
    "mask-generation": {"annotated"},
    "depth-estimation": {"images"},
    "text-to-audio": {"audio"},
    "text-generation": {"text"},
    "image-text-to-text": {"text"},
    "any-to-any": {"text"},
    "table-question-answering": {"text"},
}

# Tasks the AutoPipeline mappings don't list for a pipeline class. Without an image these
# pipelines generate, with one they edit it.
EXTRA_TASKS = {
    "Flux3DistilledModularPipeline": ["text-to-image", "image-to-image"],
    "QwenImage21Pipeline": ["text-to-image", "image-to-image"],
}

DIFFUSERS_OUTPUTS = {"text-to-audio": {"audio"}}  # every other diffusers task: images/frames


@lru_cache
def data():
    with open(Path(__file__).with_name("manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def input_spec(library, task):
    """[(keyword or None, box)]; diffusers inputs are always keywords of __call__."""
    if library == "diffusers":
        names = {"text": "prompt", "image": "image", "image2": "mask_image", "video": "video"}
        return [(names[b], b) for b in data()["diffusers"]["tasks"][task]["boxes"]]

    spec = TRANSFORMERS_INPUTS.get(task) or BY_TYPE.get(
        data()["transformers"]["tasks"][task]["type"], ["text"])

    return [tuple(s.split("=", 1)) if "=" in s else (None, s) for s in spec]


def boxes(library, task):
    return {box for _, box in input_spec(library, task)}


def output_kinds(library, task):
    if library == "diffusers":
        return DIFFUSERS_OUTPUTS.get(task, {"images"})

    return TRANSFORMERS_OUTPUTS.get(task, set())


def candidates(info):
    """Tasks a model fits, best first, from hub.cached_info(); [] for None.
    transformers: tasks whose model classes include the architectures, then tasks that accept
    the model type. diffusers: the task of the pipeline class itself, then the other tasks of
    its family (e.g. SD text-to-image also does image-to-image and inpainting)."""
    if not info:
        return []

    lib = data()[info["library"]]

    if info["library"] == "transformers":
        found = [t for a in info["architectures"] for t in lib["classes"].get(a, [])]
        found += lib["model_types"].get(info["model_type"], [])
    else:
        name = info["class_name"]
        fams = [by_task for by_task in lib["families"].values() if name in by_task.values()]
        found = [t for by_task in fams for t, c in by_task.items() if c == name]
        found += [t for by_task in fams for t in by_task] + EXTRA_TASKS.get(name, [])

    return list(dict.fromkeys(found))

