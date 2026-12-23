"""Write manifest.json during the image build: every task and the model classes behind it,
read from the installed transformers and diffusers.

The running app reads this file instead of importing either library, so the model
picker needs only huggingface_hub; a library is imported once a model needs it.
Usage: python build_manifest.py <out.json>
"""

import inspect
import json
import sys

from transformers.pipelines import SUPPORTED_TASKS

# RL-only, no file input to give it.
HIDDEN = {"decision"}


def transformers_part():
    tasks, classes, model_types = {}, {}, {}
    for task in sorted(SUPPORTED_TASKS):
        if task in HIDDEN:
            continue

        tasks[task] = {"type": SUPPORTED_TASKS[task].get("type", "text")}

        for auto in SUPPORTED_TASKS[task].get("pt", ()):
            mapping = getattr(getattr(auto, "_model_mapping", None), "_model_mapping", {})
            for model_type, cls in mapping.items():
                model_types.setdefault(model_type, [])
                if task not in model_types[model_type]:
                    model_types[model_type].append(task)

                for name in cls if isinstance(cls, (list, tuple)) else [cls]:
                    classes.setdefault(name, [])
                    if task not in classes[name]:
                        classes[name].append(task)

    return {"tasks": tasks, "classes": classes, "model_types": model_types}


# diffusers' AutoPipeline mappings, by task name.
DIFFUSERS_MAPPINGS = {
    "text-to-image": "AUTO_TEXT2IMAGE_PIPELINES_MAPPING",
    "image-to-image": "AUTO_IMAGE2IMAGE_PIPELINES_MAPPING",
    "inpainting": "AUTO_INPAINT_PIPELINES_MAPPING",
    "text-to-video": "AUTO_TEXT2VIDEO_PIPELINES_MAPPING",
    "image-to-video": "AUTO_IMAGE2VIDEO_PIPELINES_MAPPING",
    "video-to-video": "AUTO_VIDEO2VIDEO_PIPELINES_MAPPING",
    "text-to-audio": "AUTO_TEXT2AUDIO_PIPELINES_MAPPING",
}

# __call__ parameters that are inputs, and the box each fills.
DIFFUSERS_INPUTS = {"prompt": "text", "image": "image", "mask_image": "image2", "video": "video"}


def diffusers_part():
    from diffusers.pipelines import auto_pipeline

    tasks, families = {}, {}
    for task, mapping_name in DIFFUSERS_MAPPINGS.items():
        mapping = getattr(auto_pipeline, mapping_name, None)
        if not mapping:
            continue

        counts = {}
        for family, cls in mapping.items():
            families.setdefault(family, {})[task] = cls.__name__

            params = inspect.signature(cls.__call__).parameters
            boxes = tuple(sorted(box for name, box in DIFFUSERS_INPUTS.items() if name in params))
            counts[boxes] = counts.get(boxes, 0) + 1

        # The input boxes most of the task's classes take; shown before a model is chosen.
        # Once it is, the boxes come from that model's own pipeline class.
        tasks[task] = {"boxes": list(max(counts, key=counts.get))}

    return {"tasks": tasks, "families": families}


if __name__ == "__main__":
    import diffusers
    import transformers

    manifest = {"versions": {"transformers": transformers.__version__,
                             "diffusers": diffusers.__version__},
                "transformers": transformers_part(), "diffusers": diffusers_part()}

    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)

    print(f"manifest: {len(manifest['transformers']['tasks'])} transformers tasks, "
          f"{len(manifest['diffusers']['tasks'])} diffusers tasks, "
          f"{len(manifest['diffusers']['families'])} diffusers families")
