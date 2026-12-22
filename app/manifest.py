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
# Tasks of diffusers modular pipelines, which the AutoPipeline mappings don't list.
MODULAR_TASKS = {
    "Flux3DistilledModularPipeline": ["text-to-image", "image-to-image"],
}
DIFFUSERS_OUTPUTS = {"text-to-audio": {"audio"}}  # every other diffusers task: images/frames


@lru_cache
def data():
    with open(Path(__file__).with_name("manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def tasks(library=None):
    """Task names of one library, or of both."""
    libs = [library] if library else LIBRARIES
    return sorted({t for lib in libs for t in data()[lib]["tasks"]})


def libraries_for(task):
    return [lib for lib in LIBRARIES if task in data()[lib]["tasks"]]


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


def candidates(info, hub_tag=None):
    """Tasks a model fits, best first, from hub.cached_info()/remote_info() output.
    transformers: the Hub tag, tasks whose model classes include the architectures, then
    tasks that accept the model type. diffusers: the Hub tag, the task of the pipeline
    class itself, then the other tasks of its family (e.g. SD text-to-image also does
    image-to-image and inpainting)."""
    library = info.get("library")
    if library not in LIBRARIES:
        return []
    lib = data()[library]
    out = [hub_tag] if hub_tag in lib["tasks"] else []
    if library == "transformers":
        found = [t for a in info.get("architectures") or [] for t in lib["classes"].get(a, [])]
        found += lib["model_types"].get(info.get("model_type"), [])
    else:
        name = info.get("class_name")
        fams = [f for f, by_task in lib["families"].items() if name in by_task.values()]
        found = [t for f in fams for t, c in lib["families"][f].items() if c == name]
        found += [t for f in fams for t in lib["families"][f]]
        found += [t for t in MODULAR_TASKS.get(name, []) if t in lib["tasks"]]
    for t in found:
        if t not in out:
            out.append(t)
    return out
